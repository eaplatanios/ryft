use std::collections::HashSet;

use ryft_core::macros::check_count;
use ryft_core::{
    ArrayType, CUSTOM_CALL_OPERATION_NAME, CustomCallArrayAttribute, CustomCallAttribute, CustomCallOperation,
    DataType, Dimension, EffectClass, Layout, Memory, ProgramError, Shape,
};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::dialects::stable_hlo::{CustomCallApiVersion, CustomCallMemoryLayouts};
use ryft_mlir::{
    Attribute, AttributeRef, Block, BlockRef, Context as MlirContext, LocationRef, NamedAttributeRef,
    Operation as MlirOperation, Region as MlirRegion, Size as MlirSize, StringRef, Type as MlirType,
    Value as MlirValue, ValueRef,
};
use ryft_xla_sys::mlir::dialects::mosaic::gpu::MOSAIC_GPU_FFI_TARGET;

use crate::kernels::PEER_COUNTERS_ATTRIBUTE;
use crate::lowering::effects::EffectTokens;
use crate::lowering::types::lower_storage_padding;
use crate::operations::assertions::lower_output_extent_validation;
use crate::{
    ArrayTypeLoweringExtension, CustomCallOperationExtension, Error, LowerableOperation, LoweringContext,
    LoweringError, MemberLowerableOperation, MemoryLoweringExtension, ProgramLoweringOperation,
    RUNTIME_REQUIREMENTS_ATTRIBUTE, Type,
};

impl LowerableOperation for CustomCallOperation {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        check_count!("input", input_types, input_values.len(), ProgramError);
        check_count!("output", output_types, self.output_types().len(), ProgramError);

        for requirement in self.runtime_requirements()? {
            context.add_runtime_requirement(requirement)?;
        }

        let (mut block, mlir_context, location) = (context.block(), context.mlir_context(), context.location());

        // XLA rejects custom call operands with dynamic dimensions, so each bounded dynamic input crosses the foreign
        // boundary as its dense buffer at the inclusive bound, as in the mixed form below. Outputs are static here.
        let physical_input_types = input_types
            .iter()
            .map(|input_type| custom_call_physical_type(input_type, "input"))
            .collect::<Result<Vec<_>, _>>()?;
        let physical_inputs = input_values
            .iter()
            .zip(input_types)
            .map(|(input, input_type)| input_type.lower_physical_storage(*input, &mut block, mlir_context, location))
            .collect::<Result<Vec<_>, _>>()?;

        let results = lower_custom_call(
            self,
            &physical_inputs,
            &physical_input_types,
            output_types,
            context.effect_tokens_mut(),
            &mut block,
            mlir_context,
            location,
        )?;

        lower_custom_call_output_memories(results, output_types, &mut block, mlir_context, location)
    }
}

impl MemberLowerableOperation<Type> for CustomCallOperation {
    fn lower_in_parent<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[Type],
        output_types: &[Type],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        check_count!("input", input_types, input_values.len(), ProgramError);
        check_count!("output", output_types, self.output_types().len(), ProgramError);

        for requirement in self.runtime_requirements()? {
            context.add_runtime_requirement(requirement)?;
        }

        let mlir_context = context.mlir_context();
        let location = context.location();
        let block = &mut context.block();
        let effect_tokens = context.effect_tokens_mut();

        let dynamic_output_dimension_count = self
            .output_types()
            .iter()
            .flat_map(|output_type| output_type.shape().dimensions())
            .filter(|dimension| matches!(dimension, Dimension::Dynamic(_)))
            .count();
        let Some(array_input_count) = input_values.len().checked_sub(dynamic_output_dimension_count) else {
            return Err(ProgramError::InvalidInputCount {
                expected: dynamic_output_dimension_count,
                actual: input_values.len(),
            }
            .into());
        };

        let (array_inputs, output_extents) = input_values.split_at(array_input_count);
        let array_input_types = input_types[..array_input_count]
            .iter()
            .map(|r#type| <&ArrayType>::try_from(r#type).cloned())
            .collect::<Result<Vec<_>, _>>()?;

        // Type inference refines the declared dynamic output axes whose extents are exact (e.g., those of eager
        // dimension values) to static axes, which are allocated at that extent and need no runtime refinement.
        let refined_output_types = output_types
            .iter()
            .map(|r#type| <&ArrayType>::try_from(r#type).cloned())
            .collect::<Result<Vec<_>, _>>()?;

        // An exact trailing extent input refines every occurrence of its dimension identity. Validate the symbolic
        // extent inputs of refined axes before omitting them, and retain the predicate to gate the foreign invocation
        // itself.
        let validation = lower_output_extent_validation(
            self.output_types(),
            output_extents,
            &input_types[array_input_count..],
            &refined_output_types,
            effect_tokens,
            block,
            mlir_context,
            location,
        )?;

        let physical_input_types = array_input_types
            .iter()
            .map(|input_type| custom_call_physical_type(input_type, "input"))
            .collect::<Result<Vec<_>, _>>()?;
        let mut physical_output_types = refined_output_types
            .iter()
            .map(|output_type| custom_call_physical_type(output_type, "output"))
            .collect::<Result<Vec<_>, _>>()?;

        for alias in self.input_output_aliases() {
            // The aliased buffer takes the input's physical bounds but retains the output's kernel layout contract.
            let (Some(input_type), Some(output_type)) =
                (physical_input_types.get(alias.input_index()), physical_output_types.get_mut(alias.output_index()))
            else {
                return Err(Error::Lowering(LoweringError::UnsupportedOperation {
                    operation: CUSTOM_CALL_OPERATION_NAME.to_string(),
                    reason: format!(
                        "`{CUSTOM_CALL_OPERATION_NAME}` alias `{alias}` does not connect an array input \
                         and an array output",
                    ),
                }));
            };

            *output_type = input_type.clone().with_layout(output_type.layout().cloned());
        }

        // XLA custom calls accept only static operands, so each bounded dynamic array input crosses the foreign
        // boundary as its dense buffer at the inclusive bound, exactly like the results allocated above. The kernel
        // therefore sees the whole buffer at the bound, whose elements beyond the runtime extent are unspecified.
        // An aliased output reuses that static operand buffer, and its logical extent is reattached after the call.
        // Static inputs pass through unchanged.
        let physical_inputs = array_inputs
            .iter()
            .zip(&array_input_types)
            .map(|(input, input_type)| input_type.lower_physical_storage(*input, block, mlir_context, location))
            .collect::<Result<Vec<_>, _>>()?;

        let results = if let Some(predicate) = validation {
            // A separate assertion token cannot gate a pure or nullary foreign ABI. The conditional keeps every
            // foreign effect in the valid branch. Its false results are unreachable because validation reports an
            // execution failure, so placeholders only satisfy StableHLO's requirement for matching branch signatures.
            let token_class = custom_call_token_class(self)?;
            let entry_token =
                token_class.map(|class| effect_tokens.get_or_create(class, block, location)).transpose()?;

            let mut true_region = mlir_context.region();
            let true_block = true_region.append_block(mlir_context.block_with_no_arguments())?;
            let mut true_block = true_block.as_ref();
            let mut true_tokens = *effect_tokens;
            let mut true_outputs = lower_custom_call(
                self,
                &physical_inputs,
                &physical_input_types,
                &physical_output_types,
                &mut true_tokens,
                &mut true_block,
                mlir_context,
                location,
            )?;

            if let Some(class) = token_class {
                // The call above has set this token, so this only reads it.
                true_outputs.push(true_tokens.get_or_create(class, &mut true_block, location)?);
            }

            true_block.append_operation(stable_hlo::r#return(&true_outputs, location)?)?;

            let mut false_region = mlir_context.region();
            let false_block = false_region.append_block(mlir_context.block_with_no_arguments())?;
            let mut false_block = false_block.as_ref();
            let mut false_outputs = physical_output_types
                .iter()
                .enumerate()
                .map(|(index, r#type)| {
                    // Aliased outputs share their input's operand buffer at the bound. Forward that buffer instead
                    // of constructing a placeholder in this unreachable branch.
                    if let Some(alias) = self.input_output_aliases().iter().find(|alias| alias.output_index() == index)
                    {
                        return Ok(physical_inputs[alias.input_index()]);
                    }

                    // XLA aborts on any `FP6` constant, so the placeholder broadcasts the storage padding of its
                    // data type, which is a value that every data type can represent without one.
                    let padding = lower_storage_padding(r#type.data_type(), &mut false_block, mlir_context, location)?;

                    if r#type.rank() == 0 {
                        return Ok(padding);
                    }

                    let placeholder = false_block.append_operation(stable_hlo::broadcast(
                        padding,
                        r#type.lower(mlir_context, location)?,
                        &[],
                        location,
                    )?)?;

                    Ok(placeholder.result(0)?.as_ref())
                })
                .collect::<Result<Vec<_>, Error>>()?;

            if let Some(token) = entry_token {
                false_outputs.push(token);
            }

            false_block.append_operation(stable_hlo::r#return(&false_outputs, location)?)?;

            let guarded = block.append_operation(stable_hlo::r#if(predicate, true_region, false_region, location)?)?;
            if let Some(class) = token_class {
                effect_tokens.set(class, guarded.result(physical_output_types.len())?.as_ref());
            }
            (0..physical_output_types.len())
                .map(|index| Ok(guarded.result(index)?.as_ref()))
                .collect::<Result<Vec<_>, Error>>()?
        } else {
            lower_custom_call(
                self,
                &physical_inputs,
                &physical_input_types,
                &physical_output_types,
                effect_tokens,
                block,
                mlir_context,
                location,
            )?
        };

        // The declared memories apply to the allocations at the bounds, after the conditional that may guard the call.
        let mut results =
            lower_custom_call_output_memories(results, &physical_output_types, block, mlir_context, location)?;
        let i32_scalar_type = mlir_context.tensor_type(mlir_context.signless_integer_type(32), &[], None, location)?;

        // The trailing extent inputs are ordered by output and then by axis, with one per declared dynamic axis.
        let mut output_extents = output_extents.iter().copied();
        for (output_index, output_type) in self.output_types().iter().enumerate() {
            let mut refined_type = physical_output_types[output_index].clone();
            let refined_dimensions = refined_output_types[output_index].shape().dimensions();
            let dynamic_axes = output_type
                .shape()
                .dimensions()
                .iter()
                .enumerate()
                .filter(|(_, dimension)| matches!(dimension, Dimension::Dynamic(_)));

            for ((axis, _), extent) in dynamic_axes.zip(&mut output_extents) {
                let Some(dimension @ Dimension::Dynamic(_)) = refined_dimensions.get(axis).cloned() else {
                    continue;
                };

                let extent = block.append_operation(stable_hlo::convert(extent, i32_scalar_type, location)?)?;
                let extent = extent.result(0)?.as_ref();
                let mut dimensions = refined_type.shape().dimensions().to_vec();
                dimensions[axis] = dimension;
                refined_type = refined_type.with_shape(Shape::new(dimensions));
                let refined_tensor_type = refined_type.lower(mlir_context, location)?;
                let result = block.append_operation(stable_hlo::set_dimension_size(
                    results[output_index],
                    extent,
                    refined_tensor_type,
                    axis,
                    location,
                )?)?;

                results[output_index] = result.result(0)?.as_ref();
            }
        }

        Ok(results)
    }
}

/// Returns the complete dense minor-to-major permutation delivered to an XLA custom call for `array_type`.
/// Unspecified layouts use contiguous row-major order.
///
/// # Errors
///
/// Returns a lowering error for strides, tiles, and invalid dimension permutations.
pub fn custom_call_layout(array_type: &ArrayType) -> Result<Vec<usize>, Error> {
    let Some(layout) = array_type.layout() else {
        return Ok((0..array_type.rank()).rev().collect());
    };

    let Layout::Tiled(layout) = layout else {
        return Err(Error::Lowering(LoweringError::UnsupportedOperation {
            operation: CUSTOM_CALL_OPERATION_NAME.to_string(),
            reason: format!("`{CUSTOM_CALL_OPERATION_NAME}` with strided array layout `{layout}`"),
        }));
    };

    if !layout.tiles().is_empty() {
        return Err(Error::Lowering(LoweringError::UnsupportedOperation {
            operation: CUSTOM_CALL_OPERATION_NAME.to_string(),
            reason: format!("`{CUSTOM_CALL_OPERATION_NAME}` with tiled array layout `{layout}`"),
        }));
    }

    if layout.rank() != array_type.rank()
        || layout.minor_to_major().iter().any(|axis| *axis >= array_type.rank())
        || layout.minor_to_major().iter().collect::<HashSet<_>>().len() != array_type.rank()
    {
        return Err(Error::Lowering(LoweringError::UnsupportedOperation {
            operation: CUSTOM_CALL_OPERATION_NAME.to_string(),
            reason: format!(
                "`{}` with invalid array layout `{}` for rank-{} type `{}`",
                CUSTOM_CALL_OPERATION_NAME,
                layout,
                array_type.rank(),
                array_type,
            ),
        }));
    }

    Ok(layout.minor_to_major().to_vec())
}

/// Returns the statically shaped buffer type that crosses the foreign boundary for one custom call array `input` or
/// `output`, which `role` names. Every bounded dynamic dimension is widened to its inclusive upper bound, because XLA
/// custom calls accept only static operand and result shapes.
///
/// # Errors
///
/// Returns [`LoweringError::UnsupportedOperation`] for a dynamic dimension without a finite upper bound.
fn custom_call_physical_type(r#type: &ArrayType, role: &str) -> Result<ArrayType, Error> {
    let dimensions = r#type
        .shape()
        .dimensions()
        .iter()
        .map(|dimension| match dimension {
            Dimension::Static(extent) => Ok(Dimension::Static(*extent)),
            Dimension::Dynamic(variable) => variable
                .bounds()
                .upper()
                .and_then(|upper| upper.checked_sub(1))
                .map(Dimension::Static)
                .ok_or_else(|| {
                    Error::Lowering(LoweringError::UnsupportedOperation {
                        operation: CUSTOM_CALL_OPERATION_NAME.to_string(),
                        reason: format!(
                            "`{CUSTOM_CALL_OPERATION_NAME}` {role} dimension `{variable}` needs a finite upper bound \
                             for physical buffer allocation",
                        ),
                    })
                }),
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(r#type.clone().with_shape(Shape::new(dimensions)))
}

/// Returns the class of the effect token that a custom call threads for its effect class. That is the ordered assertion
/// token for [`EffectClass::OrderedAssertion`], the ordered I/O token for both [`EffectClass::OrderedIo`] and
/// [`EffectClass::DeviceOrderedIo`], and no token for pure and [`EffectClass::UnorderedIo`] calls.
///
/// # Errors
///
/// Returns [`LoweringError::UnresolvedState`] for [`EffectClass::OrderedState`], whose state must be resolved before
/// lowering.
fn custom_call_token_class(operation: &CustomCallOperation) -> Result<Option<EffectClass>, Error> {
    match operation.effect_class() {
        None | Some(EffectClass::UnorderedIo) => Ok(None),
        Some(EffectClass::OrderedAssertion) => Ok(Some(EffectClass::OrderedAssertion)),
        Some(EffectClass::OrderedIo | EffectClass::DeviceOrderedIo) => Ok(Some(EffectClass::OrderedIo)),
        Some(EffectClass::OrderedState) => Err(Error::Lowering(LoweringError::UnresolvedState {
            construct: format!("{} {}", CUSTOM_CALL_OPERATION_NAME, operation.target_name()),
        })),
    }
}

/// Lowers one custom call to a `stablehlo.custom_call` using the typed FFI calling convention (i.e.,
/// `api_version = 4`). Typed attributes become the `backend_config` dictionary. Array layouts, which are the declared
/// input layouts (with a row-major default) and the output types' own layouts, become StableHLO operand and result
/// layout lists, and flat input and output aliases become StableHLO output operand aliases. A call with an ordered
/// effect class additionally consumes and produces the current token of its ordering domain, which is the ordered
/// assertion chain or the ordered I/O chain for both [`EffectClass::OrderedIo`] and [`EffectClass::DeviceOrderedIo`].
/// Calls in that class therefore remain ordered even when their array results do not carry a data dependency, and their
/// handlers receive a trailing token argument and result. An [`EffectClass::UnorderedIo`] call is only marked
/// `has_side_effect = true`, which keeps it alive without ordering it and gives its handler the same ABI without tokens
/// as a pure call, matching JAX's `has_side_effect=True`. A native peer call with [`PEER_COUNTERS_ATTRIBUTE`] is marked
/// the same way, and its handler receives a zeroed counter buffer as an additional trailing input that a private output
/// aliases. The XLA runtime resolves handlers through the target name at execution time (e.g., handlers registered with
/// [`Client::register_ffi_handler`](ryft_pjrt::Client::register_ffi_handler)).
#[allow(clippy::too_many_arguments)]
fn lower_custom_call<'b, 'c: 'b, 't: 'c>(
    operation: &CustomCallOperation,
    input_values: &[ValueRef<'b, 'c, 't>],
    input_types: &[ArrayType],
    output_types: &[ArrayType],
    effect_tokens: &mut EffectTokens<'b, 'c, 't>,
    block: &mut BlockRef<'b, 'c, 't>,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
    let token_class = custom_call_token_class(operation)?;
    let has_token = token_class.is_some();

    check_count!("input", input_types, input_values.len(), ProgramError);

    // Input type layouts describe the incoming values. The kernel receives the call's declared layouts instead,
    // with omitted declarations and `None` entries requesting dense row-major storage.
    let input_types = input_types
        .iter()
        .enumerate()
        .map(|(index, input_type)| {
            input_type.clone().with_layout(operation.input_layouts().get(index).cloned().flatten())
        })
        .collect::<Vec<_>>();
    let input_types = input_types.as_slice();

    // The annotations that lowering consumes are not part of the configuration that the kernel receives.
    let attributes = lower_custom_call_attributes(
        operation
            .attributes()
            .iter()
            .filter(|(name, _)| name != RUNTIME_REQUIREMENTS_ATTRIBUTE && name != PEER_COUNTERS_ATTRIBUTE),
        mlir_context,
        location,
    )?;

    let configuration = mlir_context.dictionary_attribute(&attributes);

    let mut operands = input_types.iter().map(custom_call_layout).collect::<Result<Vec<_>, _>>()?;
    let mut results = output_types.iter().map(custom_call_layout).collect::<Result<Vec<_>, _>>()?;
    if has_token {
        operands.push(Vec::new());
        results.push(Vec::new());
    }

    let mut lowered_inputs = input_values.to_vec();
    if let Some(token_class) = token_class {
        lowered_inputs.push(effect_tokens.get_or_create(token_class, block, location)?);
    }

    let mut lowered_output_types = output_types
        .iter()
        .map(|output_type| output_type.lower(mlir_context, location).map(|r#type| r#type.as_ref()))
        .collect::<Result<Vec<_>, _>>()?;
    if has_token {
        lowered_output_types.push(mlir_context.stable_hlo_token_type()?.as_ref());
    }

    // Peer counters must start at zero for every invocation, including concurrent executions of one executable.
    // Alias a private output to the zero input so XLA owns writable storage until the collective completes.
    let peer_counters = operation.attributes().iter().find_map(|(name, value)| match value {
        CustomCallAttribute::U32(words) if name == PEER_COUNTERS_ATTRIBUTE => Some(*words),
        _ => None,
    });

    let counter_alias = if let Some(words) = peer_counters {
        let counters = ArrayType::new_static(DataType::U32, [words as usize]);
        operands.push(custom_call_layout(&counters)?);
        results.push(custom_call_layout(&counters)?);
        let alias = (lowered_inputs.len(), lowered_output_types.len());
        lowered_inputs.push(counters.lower_i64_splat(0, block, location)?);
        lowered_output_types.push(counters.lower(mlir_context, location)?.as_ref());
        Some(alias)
    } else {
        None
    };

    // StableHLO uses a tuple index only for multiple results. Count any token and private counters first.
    let output_operand_aliases = operation
        .input_output_aliases()
        .iter()
        .map(|alias| (alias.input_index(), alias.output_index()))
        .chain(counter_alias)
        .map(|(input, output)| {
            let indices = (lowered_output_types.len() > 1).then_some(output);
            mlir_context.stable_hlo_output_operand_alias(indices.as_slice(), input, &[])
        })
        .collect::<Result<Vec<_>, _>>()?;

    let memory_layouts = Some(CustomCallMemoryLayouts { operands, results });
    let mut call = stable_hlo::custom_call(
        lowered_inputs.as_slice(),
        operation.target_name(),
        operation.has_side_effect() || peer_counters.is_some(),
        Some(configuration.as_ref()),
        CustomCallApiVersion::TypedFfi,
        &[],
        memory_layouts,
        output_operand_aliases.as_slice(),
        None,
        &lowered_output_types,
        location,
    )?;

    // Only a checked peer binding receives the private counters. Leave the attributes of all other handlers untouched,
    // even if their configuration happens to use the same name.
    if peer_counters.is_some()
        && operation.target_name() == MOSAIC_GPU_FFI_TARGET
        && let Some((_, flags)) = operation.attributes().iter().find(|(name, _)| name == "symmetric_memory_parameters")
    {
        let spaces = peer_result_memory_spaces(operation, input_types.len(), flags)?;
        let attribute = mlir_context.named_attribute(
            mlir_context.identifier("results_memory_spaces"),
            mlir_context.string_attribute(spaces.as_str()),
        );
        call.set_discardable_attribute("mhlo.frontend_attributes", mlir_context.dictionary_attribute(&[attribute]));
    }

    let lowered = block.append_operation(call)?;

    if let Some(token_class) = token_class {
        effect_tokens.set(token_class, lowered.result(output_types.len())?.as_ref());
    }

    (0..output_types.len()).map(|index| Ok(lowered.result(index)?.as_ref())).collect()
}

/// Translates the pinned Mosaic handler's flat buffer flags to XLA result indices. The backend configuration controls
/// address exchange and the frontend attribute requests the corresponding allocations in the GPU collective memory
/// space (`MemorySpaceColor::kCollective`, 7).
///
/// ```text
/// Handler buffers    Input   Counters   Output 0   Output 1   Output 2   Counters
/// Flags                0        0          1          0          1          0
/// XLA Results                          {0:7,2:7}
/// ```
///
/// # Errors
///
/// Rejects a malformed list or a request for anything other than unaliased array results. In particular, neither slot
/// of the private counter allocation can require symmetric addresses.
fn peer_result_memory_spaces(
    operation: &CustomCallOperation,
    inputs: usize,
    flags: &CustomCallAttribute,
) -> Result<String, Error> {
    let invalid = || {
        Error::Lowering(LoweringError::UnsupportedOperation {
            operation: CUSTOM_CALL_OPERATION_NAME.to_owned(),
            reason: "expected one flag per Mosaic GPU buffer selecting only unaliased outputs".to_owned(),
        })
    };

    let CustomCallAttribute::String(flags) = flags else { return Err(invalid()) };
    let mut flags = flags.split(',');
    if (0..=inputs).any(|_| flags.next() != Some("0")) {
        return Err(invalid());
    }

    let mut spaces = Vec::new();
    for index in 0..operation.output_types().len() {
        match flags.next() {
            Some("0") => {}
            Some("1") if !operation.input_output_aliases().iter().any(|alias| alias.output_index() == index) => {
                spaces.push(format!("{index}:7"));
            }
            _ => return Err(invalid()),
        }
    }

    if spaces.is_empty() || flags.next() != Some("0") || flags.next().is_some() {
        return Err(invalid());
    }

    Ok(format!("{{{}}}", spaces.join(",")))
}

/// Lowers named custom call attributes to MLIR named attributes, in declaration order.
/// Refer to [`lower_custom_call_attribute`] for the encoding of each attribute kind.
fn lower_custom_call_attributes<'o, 'c, 't: 'c>(
    attributes: impl IntoIterator<Item = &'o (String, CustomCallAttribute)>,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<Vec<NamedAttributeRef<'c, 't>>, Error> {
    attributes
        .into_iter()
        .map(|(name, value)| {
            let value = lower_custom_call_attribute(value, mlir_context, location)?;
            Ok(mlir_context.named_attribute(mlir_context.identifier(name.as_str()), value))
        })
        .collect()
}

/// Lowers one typed custom call attribute to the MLIR attribute that XLA's typed FFI decodes into the matching handler
/// attribute type, as implemented in XLA's
/// [`xla/ffi/attribute_map.cc`](https://github.com/openxla/xla/blob/main/xla/ffi/attribute_map.cc). Signed integers
/// become signless integer attributes and unsigned integers become unsigned integer attributes of the same width,
/// because the FFI decodes integer signedness from the attribute type. Signed integer and floating-point arrays become
/// dense array attributes, while unsigned arrays become dense elements attributes of a rank-1 unsigned tensor type,
/// which is the only unsigned array encoding that the FFI decodes. Binary data becomes a string attribute holding the
/// exact bytes, and dictionaries recurse.
fn lower_custom_call_attribute<'c, 't: 'c>(
    attribute: &CustomCallAttribute,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<AttributeRef<'c, 't>, Error> {
    let unsigned_tensor_type = |bit_width: usize, length: usize| {
        mlir_context.tensor_type(
            mlir_context.unsigned_integer_type(bit_width),
            &[MlirSize::Static(length)],
            None,
            location,
        )
    };

    Ok(match attribute {
        CustomCallAttribute::String(string) => mlir_context.string_attribute(string.as_str()).as_ref(),
        CustomCallAttribute::Bytes(bytes) => mlir_context.string_attribute(StringRef::from(bytes.as_slice())).as_ref(),
        CustomCallAttribute::Boolean(boolean) => mlir_context.boolean_attribute(*boolean).as_ref(),
        CustomCallAttribute::I8(integer) => {
            mlir_context.integer_attribute(mlir_context.signless_integer_type(8), i64::from(*integer)).as_ref()
        }
        CustomCallAttribute::I16(integer) => {
            mlir_context.integer_attribute(mlir_context.signless_integer_type(16), i64::from(*integer)).as_ref()
        }
        CustomCallAttribute::I32(integer) => {
            mlir_context.integer_attribute(mlir_context.signless_integer_type(32), i64::from(*integer)).as_ref()
        }
        CustomCallAttribute::I64(integer) => {
            mlir_context.integer_attribute(mlir_context.signless_integer_type(64), *integer).as_ref()
        }
        CustomCallAttribute::U8(integer) => {
            mlir_context.integer_attribute(mlir_context.unsigned_integer_type(8), i64::from(*integer)).as_ref()
        }
        CustomCallAttribute::U16(integer) => {
            mlir_context.integer_attribute(mlir_context.unsigned_integer_type(16), i64::from(*integer)).as_ref()
        }
        CustomCallAttribute::U32(integer) => {
            mlir_context.integer_attribute(mlir_context.unsigned_integer_type(32), i64::from(*integer)).as_ref()
        }
        CustomCallAttribute::U64(integer) => {
            // MLIR stores integer attributes as 64-bit words and the unsigned type reinterprets their bits.
            mlir_context
                .integer_attribute(mlir_context.unsigned_integer_type(64), integer.cast_signed())
                .as_ref()
        }
        CustomCallAttribute::F32(float) => {
            mlir_context.float_attribute(mlir_context.float32_type(), f64::from(*float)).as_ref()
        }
        CustomCallAttribute::F64(float) => mlir_context.float_attribute(mlir_context.float64_type(), *float).as_ref(),
        CustomCallAttribute::Array(array) => match array {
            CustomCallArrayAttribute::I8(values) => mlir_context.dense_i8_array_attribute(values)?.as_ref(),
            CustomCallArrayAttribute::I16(values) => mlir_context.dense_i16_array_attribute(values)?.as_ref(),
            CustomCallArrayAttribute::I32(values) => mlir_context.dense_i32_array_attribute(values)?.as_ref(),
            CustomCallArrayAttribute::I64(values) => mlir_context.dense_i64_array_attribute(values)?.as_ref(),
            CustomCallArrayAttribute::U8(values) => {
                mlir_context.dense_u8_elements_attribute(unsigned_tensor_type(8, values.len())?, values)?.as_ref()
            }
            CustomCallArrayAttribute::U16(values) => {
                mlir_context.dense_u16_elements_attribute(unsigned_tensor_type(16, values.len())?, values)?.as_ref()
            }
            CustomCallArrayAttribute::U32(values) => {
                mlir_context.dense_u32_elements_attribute(unsigned_tensor_type(32, values.len())?, values)?.as_ref()
            }
            CustomCallArrayAttribute::U64(values) => {
                mlir_context.dense_u64_elements_attribute(unsigned_tensor_type(64, values.len())?, values)?.as_ref()
            }
            CustomCallArrayAttribute::F32(values) => mlir_context.dense_f32_array_attribute(values)?.as_ref(),
            CustomCallArrayAttribute::F64(values) => mlir_context.dense_f64_array_attribute(values)?.as_ref(),
        },
        CustomCallAttribute::Dictionary(attributes) => mlir_context
            .dictionary_attribute(&lower_custom_call_attributes(attributes, mlir_context, location)?)
            .as_ref(),
    })
}

/// Applies the memory placements that `output_types` declare to the array `results` of one custom call. A custom call
/// has no attribute for the memory of its results, which the foreign function always produces in device memory, so
/// every result that is declared elsewhere is transferred there after the call.
fn lower_custom_call_output_memories<'b, 'c: 'b, 't: 'c>(
    results: Vec<ValueRef<'b, 'c, 't>>,
    output_types: &[ArrayType],
    block: &mut BlockRef<'b, 'c, 't>,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
    results
        .into_iter()
        .zip(output_types)
        .map(|(result, output_type)| match output_type.memory() {
            Memory::Device => Ok(result),
            memory => Ok(memory.lower_transfer(&[result], block, mlir_context, location)?[0]),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex, OnceLock};

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        BatchAxis, Composite, CustomCall, CustomCallBatching, CustomCallUnrolling, DataType, Device, DeviceMesh,
        DimensionBounds, DimensionSizeOperation, DimensionType, DimensionValue, DimensionVariable, DomainTracer,
        LogicalMesh, MeshAxis, MeshAxisType, Placeholder, PrintOperation, ProgramBuilder as ArrayIrProgramBuilder,
        ProjectedContext, Reduce, ReductionKind, ShardMapOptions, Sharding, ShardingDimension, StaticShape,
        StridedLayout, Tile, TileDimension, TiledLayout, Typed, TypedProgram, batch, differentiate_at, shard_map,
    };
    use ryft_mlir::{DialectHandle, Location, WalkOrder, WalkResult};
    use ryft_pjrt::extensions::ffi::{
        FfiAttribute, FfiAttributes, FfiBufferType, FfiCallFrame, FfiError, FfiExecutionStage, FfiHandler,
        FfiHandlerTraits, FfiInput, FfiOutput, FfiTypeId, XLA_FFI_CallFrame, XLA_FFI_Error, XLA_FFI_Handler,
    };
    use ryft_pjrt::{BufferType, ExecutionDeviceInputs, ExecutionInput, Program};

    use crate::lowering::contexts::ProgramLoweringContext;
    use crate::lowering::tests::{
        MixedValue, ProgramBuilder, execute_mixed_program, static_sharded_array_type, test_matrix_type,
        unproject_plain_program,
    };
    use crate::operations::assertions::ensure_assertion_handler_is_registered;
    use crate::sessions::tests::domain_mesh;
    use crate::tests::{
        ADD_ONE_CUSTOM_CALL_TARGET, cpu_client, ensure_add_one_handler_registered, replicated_array,
        test_compilation_options, values_from_bytes, values_to_bytes,
    };
    use crate::{
        Array, ArrayConstant, ArrayTracer, Constant, ExecutionArguments, FromPjrt, LoweringOptions, Operation,
        ProgramLoweringExtension, RuntimeError, RuntimeRequirement, Session, TracedProgram, Value, trace,
    };

    use super::*;

    /// Returns the type of an `f32` array with the provided dimensions that is replicated over `mesh`.
    fn replicated_f32_type(mesh: &DeviceMesh, dimensions: &[usize]) -> Result<ArrayType, Error> {
        Ok(ArrayType::new(DataType::F32, StaticShape::new(dimensions.to_vec()).into())
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), dimensions.len()))?)
    }

    /// Writes every element of the `f64` operand of the call frame `raw` plus one into its `f64` result of the same
    /// extents, and records the operand length in `operand_length`, so that tests can see the buffer that the handler
    /// received.
    ///
    /// # Safety
    ///
    /// `raw` must be the call frame that XLA passes to a handler, valid for the duration of the invocation.
    unsafe fn increment_f64_buffer(raw: *mut XLA_FFI_CallFrame, operand_length: &AtomicUsize) -> *mut XLA_FFI_Error {
        // SAFETY: The caller guarantees a valid call frame, and XLA provides the operand buffer and result allocation,
        // which this function checks to have the same `f64` type and extents.
        unsafe {
            let Ok(frame) = FfiCallFrame::from_c_api(raw) else { return std::ptr::null_mut() };
            if frame.register_metadata(FfiTypeId::default()) || frame.stage() != FfiExecutionStage::Execution {
                return std::ptr::null_mut();
            }
            let Ok(api) = frame.api() else { return std::ptr::null_mut() };
            let (Ok(FfiInput::Buffer { buffer: input }), Ok(FfiOutput::Buffer { buffer: output })) =
                (frame.input(0), frame.output(0))
            else {
                return FfiError::invalid_argument("expected one operand and one result buffer").to_c_api(api);
            };
            if input.element_type() != FfiBufferType::F64
                || output.element_type() != FfiBufferType::F64
                || input.dimensions() != output.dimensions()
            {
                return FfiError::invalid_argument("expected matching `f64` buffers").to_c_api(api);
            }
            let length = input.dimensions().iter().product::<i64>() as usize;
            for index in 0..length {
                *(output.data() as *mut f64).add(index) = *(input.data() as *const f64).add(index) + 1.0;
            }
            operand_length.store(length, Ordering::SeqCst);
            std::ptr::null_mut()
        }
    }

    #[test]
    fn test_custom_call_operation_lower() -> Result<(), Error> {
        // An ordered I/O custom call lowers its typed attributes, complete memory layout lists, buffer alias, and one
        // hidden ordered I/O token. A second ordered I/O call consumes that token even though the first call's array
        // result is unused, while the final pure call remains free of tokens.
        let array_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(2), Dimension::Static(3)]));
        let column_major_type = array_type.clone().with_layout(Some(TiledLayout::new(vec![0, 1], Vec::new()).into()));
        let mut builder = ProgramBuilder::new();
        let left = builder.add_input(column_major_type.clone());
        let right = builder.add_input(array_type.clone());
        let effectful =
            CustomCallOperation::new("ryft.test.scaled_add", vec![array_type.clone(), column_major_type.clone()])
                .with_attribute("scale", 2.0)
                .with_attribute("count", 4i64)
                .with_attribute("flag", true)
                .with_attribute("label", "x")
                .with_input_layouts([column_major_type.layout().cloned(), None])
                .with_input_output_alias(0, 1)?
                .with_effect_class(EffectClass::OrderedIo);
        builder.add_instruction(effectful, Vec::new(), vec![left, right], None)?;
        let printed =
            builder.add_instruction(PrintOperation::<ArrayType>::new("between"), Vec::new(), vec![right], None)?[0];
        let chained = builder.add_instruction(
            CustomCallOperation::new("ryft.test.record", vec![array_type.clone()])
                .with_effect_class(EffectClass::OrderedIo),
            Vec::new(),
            vec![printed],
            None,
        )?[0];
        let pure = CustomCallOperation::new("ryft.test.add_one", vec![array_type.clone()]);
        let output = builder.add_instruction(pure, Vec::new(), vec![chained], None)?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder; 2],
            vec![Placeholder],
        )?;
        let program = unproject_plain_program(program);
        let module = program.to_rendered_mlir("main", &LoweringOptions::new())?;

        assert_eq!(
            module,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<2x3xf32> {mhlo.layout_mode = \"{0,1}\"}, %arg1: tensor<2x3xf32>) \
                        -> tensor<2x3xf32> {
                    %0 = stablehlo.after_all  : !stablehlo.token
                    %1:3 = stablehlo.custom_call @ryft.test.scaled_add(%arg0, %arg1, %0) {api_version = 4 : i32, \
                        backend_config = {count = 4 : i64, flag = true, label = \"x\", scale = 2.000000e+00 : \
                        f64}, has_side_effect = true, operand_layouts = [dense<[0, 1]> : tensor<2xindex>, \
                        dense<[1, 0]> : tensor<2xindex>, dense<> : tensor<0xindex>], output_operand_aliases = \
                        [#stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 0, \
                        operand_tuple_indices = []>], result_layouts = [dense<[1, 0]> : tensor<2xindex>, dense<[0, \
                        1]> : tensor<2xindex>, dense<> : tensor<0xindex>]} : (tensor<2x3xf32>, tensor<2x3xf32>, \
                        !stablehlo.token) -> (tensor<2x3xf32>, tensor<2x3xf32>, !stablehlo.token)
                    %2 = stablehlo.custom_call @ryft.print(%arg1, %1#2) {api_version = 4 : i32, backend_config = \
                        {label = \"between\"}, has_side_effect = true, operand_layouts = [dense<[1, 0]> : \
                        tensor<2xindex>, dense<> : tensor<0xindex>], result_layouts = [dense<> : tensor<0xindex>]} : \
                        (tensor<2x3xf32>, !stablehlo.token) -> !stablehlo.token
                    %3:2 = stablehlo.custom_call @ryft.test.record(%arg1, %2) {api_version = 4 : i32, \
                        backend_config = {}, has_side_effect = true, operand_layouts = [dense<[1, 0]> : \
                        tensor<2xindex>, dense<> : tensor<0xindex>], result_layouts = [dense<[1, 0]> : \
                        tensor<2xindex>, dense<> : tensor<0xindex>]} : (tensor<2x3xf32>, !stablehlo.token) -> \
                        (tensor<2x3xf32>, !stablehlo.token)
                    %4 = stablehlo.custom_call @ryft.test.add_one(%3#0) {api_version = 4 : i32, backend_config = \
                        {}, operand_layouts = [dense<[1, 0]> : tensor<2xindex>], result_layouts = \
                        [dense<[1, 0]> : tensor<2xindex>]} : (tensor<2x3xf32>) -> tensor<2x3xf32>
                    return %4 : tensor<2x3xf32>
                  }
                }
            "},
        );

        // Byte-strided descriptors cannot be represented by StableHLO's custom call layouts, which are permutations.
        let strided_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(2), Dimension::Static(3)]))
            .with_layout(Some(StridedLayout::new(vec![12, 4]).into()));
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(strided_type.clone());
        let output = builder.add_instruction(
            CustomCallOperation::new("ryft.test.strided", vec![strided_type.clone()]),
            Vec::new(),
            vec![input],
            None,
        )?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder],
            vec![Placeholder],
        )?;
        let program = unproject_plain_program(program);
        assert!(matches!(
            program.to_rendered_mlir("main", &LoweringOptions::new()),
            Err(Error::Lowering(LoweringError::UnsupportedOperation { reason, .. }))
                if reason == "strided input layout `strided{12,4}`",
        ));
        Ok(())
    }

    #[test]
    fn test_custom_call_operation_lower_attributes_layouts_and_unordered_effects() -> Result<(), Error> {
        // Every attribute kind lowers to the MLIR attribute that XLA's typed FFI decodes into the matching handler
        // type, a declared input layout replaces the input's own default layout, and an unordered effectful call
        // is only marked `has_side_effect` without threading a token through its handler ABI.
        let array_type = test_matrix_type(2, 3);
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(array_type.clone());
        let operation = CustomCallOperation::new("ryft.test.configured", vec![array_type.clone()])
            .with_attribute("string", "x")
            .with_attribute("bytes", vec![0u8, 255])
            .with_attribute("boolean", true)
            .with_attribute("i8", -8i8)
            .with_attribute("i16", -16i16)
            .with_attribute("i32", -32i32)
            .with_attribute("i64", -64i64)
            .with_attribute("u8", 8u8)
            .with_attribute("u16", 16u16)
            .with_attribute("u32", 32u32)
            .with_attribute("u64", u64::MAX)
            .with_attribute("f32", 2.5f32)
            .with_attribute("f64", 3.5f64)
            .with_attribute("i8_array", vec![1i8, -2])
            .with_attribute("i16_array", vec![1i16, -2])
            .with_attribute("i32_array", vec![1i32, -2])
            .with_attribute("i64_array", vec![1i64, -2])
            .with_attribute("u8_array", CustomCallArrayAttribute::U8(vec![1, 2]))
            .with_attribute("u16_array", vec![1u16, 2])
            .with_attribute("u32_array", vec![1u32, 2])
            .with_attribute("u64_array", vec![1u64, 2])
            .with_attribute("f32_array", vec![0.5f32, 1.5])
            .with_attribute("f64_array", vec![0.25f64])
            .with_attribute(
                "dictionary",
                CustomCallAttribute::Dictionary(vec![
                    ("mode".to_string(), CustomCallAttribute::from("fast")),
                    (
                        "nested".to_string(),
                        CustomCallAttribute::Dictionary(vec![("size".to_string(), CustomCallAttribute::from(4i32))]),
                    ),
                ]),
            )
            .with_input_layouts([Some(TiledLayout::new(vec![0, 1], Vec::new()).into())])
            .with_effect_class(EffectClass::UnorderedIo);
        let output = builder.add_instruction(operation, Vec::new(), vec![input], None)?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder],
            vec![Placeholder],
        )?;
        let program = unproject_plain_program(program);
        let module = program.to_rendered_mlir("main", &LoweringOptions::new())?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32> {
                    %0 = stablehlo.custom_call @ryft.test.configured(%arg0) {api_version = 4 : i32, backend_config = {boolean = true, bytes = "\00\FF", dictionary = {mode = "fast", nested = {size = 4 : i32}}, f32 = 2.500000e+00 : f32, f32_array = array<f32: 5.000000e-01, 1.500000e+00>, f64 = 3.500000e+00 : f64, f64_array = array<f64: 2.500000e-01>, i16 = -16 : i16, i16_array = array<i16: 1, -2>, i32 = -32 : i32, i32_array = array<i32: 1, -2>, i64 = -64 : i64, i64_array = array<i64: 1, -2>, i8 = -8 : i8, i8_array = array<i8: 1, -2>, string = "x", u16 = 16 : ui16, u16_array = dense<[1, 2]> : tensor<2xui16>, u32 = 32 : ui32, u32_array = dense<[1, 2]> : tensor<2xui32>, u64 = 18446744073709551615 : ui64, u64_array = dense<[1, 2]> : tensor<2xui64>, u8 = 8 : ui8, u8_array = dense<[1, 2]> : tensor<2xui8>}, has_side_effect = true, operand_layouts = [dense<[0, 1]> : tensor<2xindex>], result_layouts = [dense<[1, 0]> : tensor<2xindex>]} : (tensor<2x3xf32>) -> tensor<2x3xf32>
                    return %0 : tensor<2x3xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_custom_call_operation_lower_binary_attributes() -> Result<(), Error> {
        let mut builder = ProgramBuilder::new();
        builder.add_instruction(
            CustomCallOperation::new("ryft.test.binary", vec![])
                .with_attribute("module", vec![0u8, 0x80, 0xff])
                .with_attribute("empty", Vec::<u8>::new()),
            vec![],
            vec![],
            None,
        )?;
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(vec![], vec![], vec![])?;
        let program = unproject_plain_program(program);
        assert_eq!(
            program.to_rendered_mlir(
                "main",
                &LoweringOptions::new()
                    .without_pruning()
                    .with_input_types(&Vec::<ArrayType>::new())
                    .with_output_types(&Vec::<ArrayType>::new())
            )?,
            indoc! {r#"
                module {
                  func.func @main() {
                    stablehlo.custom_call @ryft.test.binary() {api_version = 4 : i32, backend_config = {empty = "", module = "\00\80\FF"}, operand_layouts = [], result_layouts = []} : () -> ()
                    return
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_custom_call_operation_lower_bounded_dynamic_input() -> Result<(), Error> {
        const TARGET: &str = "ryft.test.increment_plain_bound_buffer";
        static OPERAND_LENGTH: AtomicUsize = AtomicUsize::new(0);
        static REGISTRATION: OnceLock<Result<(), ryft_pjrt::Error>> = OnceLock::new();

        unsafe extern "C" fn handler(raw: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
            // SAFETY: XLA passes a valid call frame for the duration of this invocation.
            unsafe { increment_f64_buffer(raw, &OPERAND_LENGTH) }
        }

        let client = cpu_client(1);
        REGISTRATION
            .get_or_init(|| {
                client.register_ffi_handler(
                    TARGET,
                    &client.platform_name()?,
                    FfiHandler::from(handler as XLA_FFI_Handler),
                    FfiHandlerTraits::NONE,
                )
            })
            .clone()?;

        // XLA rejects custom call operands with dynamic dimensions, so a bounded dynamic input crosses the foreign
        // boundary as its static buffer at the bound. The handler sees all eight elements of that buffer, and the
        // leading elements within the runtime extent of three reach the static result unchanged by the padding.
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(9))?);
        let input_type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Dynamic(extent)]));
        let output_type = ArrayType::new_static(DataType::F64, [8]);
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(input_type);
        let output = builder.add_instruction(
            CustomCallOperation::new(TARGET, vec![output_type]),
            Vec::new(),
            vec![input],
            None,
        )?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder],
            vec![Placeholder],
        )?;
        let module = unproject_plain_program(program).to_rendered_mlir("main", &LoweringOptions::new())?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<8xf64>, %arg1: tensor<i32>) -> tensor<8xf64> {
                    %0 = stablehlo.set_dimension_size %arg0, %arg1, dim = 0 : (tensor<8xf64>, tensor<i32>) -> tensor<?xf64, #stablehlo.bounds<8>>
                    %c = stablehlo.constant dense<8> : tensor<i32>
                    %1 = stablehlo.set_dimension_size %0, %c, dim = 0 : (tensor<?xf64, #stablehlo.bounds<8>>, tensor<i32>) -> tensor<8xf64>
                    %2 = stablehlo.custom_call @ryft.test.increment_plain_bound_buffer(%1) {api_version = 4 : i32, backend_config = {}, operand_layouts = [dense<0> : tensor<1xindex>], result_layouts = [dense<0> : tensor<1xindex>]} : (tensor<8xf64>) -> tensor<8xf64>
                    return %2 : tensor<8xf64>
                  }
                }
            "#},
        );
        let executable = client
            .compile(&Program::Mlir { bytecode: module.into_bytes() }, &test_compilation_options(client, None))?;
        let device = executable.addressable_devices()?.remove(0);
        let values = client.buffer(
            values_to_bytes(&(1..=8).map(f64::from).collect::<Vec<_>>()).as_slice(),
            BufferType::F64,
            [8u64],
            None,
            device.clone(),
            None,
        )?;
        let extent =
            client.buffer(values_to_bytes(&[3i32]).as_slice(), BufferType::I32, [0u64; 0], None, device, None)?;
        let inputs = [values, extent]
            .into_iter()
            .map(|buffer| ExecutionInput { buffer: Arc::new(buffer), donatable: false })
            .collect::<Vec<_>>();
        let outputs = executable
            .execute(
                vec![ExecutionDeviceInputs { inputs: &inputs, ..Default::default() }],
                Vec::new(),
                0,
                None,
                None,
                None,
                None,
                &[],
            )?
            .block_until_ready()?;
        let output = values_from_bytes::<f64>(&outputs[0].outputs[0].copy_to_host(None)?.r#await()?);
        assert_eq!(output.len(), 8);
        assert_eq!(output[..3], [2f64, 3.0, 4.0]);
        assert_eq!(OPERAND_LENGTH.load(Ordering::SeqCst), 8);
        Ok(())
    }

    #[test]
    fn test_custom_call_operation_lower_memory_placement() -> Result<(), Error> {
        // A foreign function returns its results in device memory, so a result that is declared in host memory is
        // transferred there after the call.
        let output_type = ArrayType::new_static(DataType::F64, [2]).with_memory(Memory::Host { pinned: true });
        let mut builder = ProgramBuilder::new();
        let output = builder.add_instruction(
            CustomCallOperation::new("ryft.test.placed", vec![output_type.clone()]),
            vec![],
            vec![],
            None,
        )?[0];
        let program =
            builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(vec![output], vec![], vec![Placeholder])?;
        let program = unproject_plain_program(program);
        assert_eq!(
            program.to_rendered_mlir("main", &LoweringOptions::new())?,
            indoc! {r#"
                module {
                  func.func @main() -> (tensor<2xf64> {mhlo.memory_kind = "pinned_host"}) {
                    %0 = stablehlo.custom_call @ryft.test.placed() {api_version = 4 : i32, backend_config = {}, operand_layouts = [], result_layouts = [dense<0> : tensor<1xindex>]} : () -> tensor<2xf64>
                    %1 = stablehlo.custom_call @annotate_device_placement(%0) {backend_config = "", has_side_effect = true, mhlo.frontend_attributes = {_xla_buffer_placement = "pinned_host"}} : (tensor<2xf64>) -> tensor<2xf64>
                    return %1 : tensor<2xf64>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_custom_call_operation_lower_threads_assertions() -> Result<(), Error> {
        // An ordered assertion call threads the assertion token, so the second call consumes the token of the first
        // even though its own result is unused. The token has an empty layout among those of the arrays.
        let scalar = ArrayType::scalar(DataType::I64);
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(scalar.clone());
        let call = CustomCallOperation::new("ryft.test.assertion", vec![scalar.clone()])
            .with_effect_class(EffectClass::OrderedAssertion);
        let first = builder.add_instruction(call.clone(), vec![], vec![input], None)?[0];
        builder.add_instruction(call, vec![], vec![input], None)?;
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![first],
            vec![Placeholder],
            vec![Placeholder],
        )?;
        let program = unproject_plain_program(program);
        let text = program.to_rendered_mlir("main", &LoweringOptions::new())?;
        let context = MlirContext::new();
        context.load_dialect(DialectHandle::func()?)?;
        context.load_dialect(DialectHandle::stable_hlo()?)?;
        let module = context.parse_module(&text)?;
        assert!(module.verify()?);
        let mut calls = Vec::new();
        module.as_operation()?.walk(WalkOrder::PreOrder, |operation| {
            if operation.name().as_str() == Ok("stablehlo.custom_call") {
                calls.push(operation);
            }
            WalkResult::Advance
        });
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].operand_count(), 2);
        assert_eq!(calls[0].result_count(), 2);
        let operands = calls[0].array_attribute("operand_layouts")?;
        let results = calls[0].array_attribute("result_layouts")?;
        assert_eq!(operands.len(), 2);
        assert_eq!(results.len(), 2);
        assert_eq!(operands.element(1)?.to_string(), "dense<> : tensor<0xindex>");
        assert_eq!(results.element(1)?.to_string(), "dense<> : tensor<0xindex>");
        assert_eq!(calls[1].operand(1)?.value()?, calls[0].result(1)?.as_ref());
        Ok(())
    }

    #[test]
    fn test_custom_call_operation_lower_threads_assertions_without_array_outputs() -> Result<(), Error> {
        // A call without array operands or results still threads the assertion token from one call to the next.
        let mut builder = ProgramBuilder::new();
        let call =
            CustomCallOperation::new("ryft.test.assertion", vec![]).with_effect_class(EffectClass::OrderedAssertion);
        builder.add_instruction(call.clone(), vec![], vec![], None)?;
        builder.add_instruction(call, vec![], vec![], None)?;
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(vec![], vec![], vec![])?;
        let program = unproject_plain_program(program);
        let module = program.to_rendered_mlir("main", &LoweringOptions::new())?;
        let mlir_context = MlirContext::new();
        mlir_context.load_dialect(DialectHandle::func()?)?;
        mlir_context.load_dialect(DialectHandle::stable_hlo()?)?;
        assert!(mlir_context.parse_module(&module)?.verify()?);
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main() {
                    %0 = stablehlo.after_all  : !stablehlo.token
                    %1 = stablehlo.custom_call @ryft.test.assertion(%0) {api_version = 4 : i32, backend_config = {}, has_side_effect = true, operand_layouts = [dense<> : tensor<0xindex>], result_layouts = [dense<> : tensor<0xindex>]} : (!stablehlo.token) -> !stablehlo.token
                    %2 = stablehlo.custom_call @ryft.test.assertion(%1) {api_version = 4 : i32, backend_config = {}, has_side_effect = true, operand_layouts = [dense<> : tensor<0xindex>], result_layouts = [dense<> : tensor<0xindex>]} : (!stablehlo.token) -> !stablehlo.token
                    return
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_custom_call_operation_lower_executes_registered_ffi_handler() -> Result<(), Error> {
        let client = cpu_client(1);
        ensure_add_one_handler_registered(client)?;
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // Eager dispatch compiles a single `stablehlo.custom_call` that resolves to the registered handler at
        // execution time.
        let input =
            replicated_array(&session, &mesh, DataType::F32, &[2, 2], &values_to_bytes(&[1.5f32, 2.5, 3.5, 4.5]));
        let operation =
            CustomCallOperation::new(ADD_ONE_CUSTOM_CALL_TARGET, vec![replicated_f32_type(&mesh, &[2, 2])?]);
        let outputs = CustomCall::custom_call(&operation, [&input])?;
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].copy_to_host()?.elements::<f32>()?, vec![2.5f32, 3.5, 4.5, 5.5]);

        // A typed `f64` attribute reaches the handler through the `backend_config` dictionary.
        let operation = operation.with_attribute("increment", 2.5f64);
        let outputs = CustomCall::custom_call(&operation, [&input])?;
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].copy_to_host()?.elements::<f32>()?, vec![4f32, 5.0, 6.0, 7.0]);

        // An aliased ordered I/O call keeps the handler ABI with only arrays while its lowering threads a hidden token.
        let input = replicated_array(&session, &mesh, DataType::F32, &[2], &values_to_bytes(&[1.5f32, 2.5]));
        let operation = CustomCallOperation::new(ADD_ONE_CUSTOM_CALL_TARGET, vec![replicated_f32_type(&mesh, &[2])?])
            .with_input_output_alias(0, 0)?
            .with_effect_class(EffectClass::OrderedIo);
        let outputs = CustomCall::custom_call(&operation, [&input])?;
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].copy_to_host()?.elements::<f32>()?, vec![2.5f32, 3.5]);
        Ok(())
    }

    #[test]
    fn test_custom_call_operation_lower_passes_attributes_to_ffi_handler() -> Result<(), Error> {
        // This handler records how XLA's typed FFI decodes every attribute of its call, which verifies that each
        // `CustomCallAttribute` kind reaches handlers with exactly its declared scalar or array element type, and that
        // bytes that are not valid UTF-8 arrive unchanged. It also rejects any token operand, because an unordered
        // effectful call uses the same ABI without tokens as a pure call.
        const TARGET: &str = "ryft.test.inspect_attributes";
        static OBSERVED_ATTRIBUTES: Mutex<Vec<String>> = Mutex::new(Vec::new());
        static REGISTRATION: OnceLock<Result<(), ryft_pjrt::Error>> = OnceLock::new();

        fn render_entry(name: &str, attribute: FfiAttribute<'_>) -> Result<String, FfiError> {
            let value = match attribute {
                FfiAttribute::Scalar { scalar } => format!("{scalar:?}"),
                FfiAttribute::Bytes { bytes } => match attribute.string() {
                    Some(string) => format!("{string:?}"),
                    None => format!("{bytes:02x?}"),
                },
                FfiAttribute::Array { array } => format!("{:?}", array.iter().collect::<Result<Vec<_>, _>>()?),
                FfiAttribute::Dictionary { dictionary } => render_dictionary(&dictionary)?,
            };
            Ok(format!("{name}={value}"))
        }

        fn render_dictionary(dictionary: &FfiAttributes<'_>) -> Result<String, FfiError> {
            let entries = dictionary
                .iter()
                .map(|entry| entry.and_then(|(name, attribute)| render_entry(name, attribute)))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(format!("{{{}}}", entries.join(", ")))
        }

        fn inspect(call_frame: &FfiCallFrame<'_>) -> Result<(), FfiError> {
            let inputs = call_frame.inputs().collect::<Result<Vec<_>, _>>()?;
            if inputs.len() != 1
                || inputs.iter().any(|FfiInput::Buffer { buffer }| buffer.element_type() == FfiBufferType::Token)
            {
                return Err(FfiError::invalid_argument("expected exactly one array input and no token input"));
            }
            let entries = call_frame
                .attributes()
                .map(|entry| entry.and_then(|(name, attribute)| render_entry(name, attribute)))
                .collect::<Result<Vec<_>, _>>()?;
            OBSERVED_ATTRIBUTES
                .lock()
                .map_err(|_| FfiError::internal("the observed attributes lock is poisoned"))?
                .push(entries.join(", "));
            Ok(())
        }

        unsafe extern "C" fn handler(call_frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
            // SAFETY: The XLA runtime passes a call frame that is valid for the duration of this invocation.
            unsafe {
                let Ok(call_frame) = FfiCallFrame::from_c_api(call_frame) else { return std::ptr::null_mut() };
                if call_frame.register_metadata(FfiTypeId::default())
                    || call_frame.stage() != FfiExecutionStage::Execution
                {
                    return std::ptr::null_mut();
                }
                let Ok(api) = call_frame.api() else { return std::ptr::null_mut() };
                match inspect(&call_frame) {
                    Ok(()) => std::ptr::null_mut(),
                    Err(error) => error.to_c_api(api),
                }
            }
        }

        let client = cpu_client(1);
        REGISTRATION
            .get_or_init(|| {
                client.register_ffi_handler(
                    TARGET,
                    &client.platform_name()?,
                    FfiHandler::from(handler as XLA_FFI_Handler),
                    FfiHandlerTraits::NONE,
                )
            })
            .clone()?;
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let input = replicated_array(&session, &mesh, DataType::F32, &[2], &values_to_bytes(&[1f32, 2.0]));
        let operation = CustomCallOperation::new(TARGET, Vec::new())
            .with_attribute("boolean", true)
            .with_attribute("bytes", CustomCallAttribute::Bytes(vec![0x00, 0xff, 0x80]))
            .with_attribute("i8", -8i8)
            .with_attribute("i16", -16i16)
            .with_attribute("i32", -32i32)
            .with_attribute("i64", -64i64)
            .with_attribute("u8", 8u8)
            .with_attribute("u16", 16u16)
            .with_attribute("u32", 32u32)
            .with_attribute("u64", u64::MAX)
            .with_attribute("f32", 2.5f32)
            .with_attribute("f64", 3.5f64)
            .with_attribute("string", "x")
            .with_attribute("i8_array", vec![1i8, -2])
            .with_attribute("i16_array", vec![1i16, -2])
            .with_attribute("i32_array", vec![1i32, -2])
            .with_attribute("i64_array", vec![1i64, -2])
            .with_attribute("u8_array", CustomCallArrayAttribute::U8(vec![1, 2]))
            .with_attribute("u16_array", vec![1u16, 2])
            .with_attribute("u32_array", vec![1u32, 2])
            .with_attribute("u64_array", vec![1u64, 2])
            .with_attribute("f32_array", vec![0.5f32, 1.5])
            .with_attribute("f64_array", vec![0.25f64])
            .with_attribute("empty_i32_array", Vec::<i32>::new())
            .with_attribute("empty_u8_array", CustomCallArrayAttribute::U8(Vec::new()))
            .with_attribute("empty_f64_array", Vec::<f64>::new())
            .with_attribute(
                "dictionary",
                CustomCallAttribute::Dictionary(vec![("size".to_string(), CustomCallAttribute::from(4i32))]),
            )
            .with_effect_class(EffectClass::UnorderedIo);
        assert!(matches!(CustomCall::custom_call(&operation, [&input]), Ok(outputs) if outputs.is_empty()));

        // Wait for the unordered I/O before inspecting the recorded attributes.
        session.synchronize()?;
        // A poisoned lock means that the handler panicked, and no error type of this test describes that.
        assert_eq!(
            *OBSERVED_ATTRIBUTES.lock().unwrap(),
            vec![
                "boolean=Predicate(true), bytes=[00, ff, 80], dictionary={size=I32(4)}, empty_f64_array=[], \
                 empty_i32_array=[], empty_u8_array=[], f32=F32(2.5), f32_array=[F32(0.5), F32(1.5)], f64=F64(3.5), \
                 f64_array=[F64(0.25)], i16=I16(-16), i16_array=[I16(1), I16(-2)], i32=I32(-32), \
                 i32_array=[I32(1), I32(-2)], i64=I64(-64), i64_array=[I64(1), I64(-2)], i8=I8(-8), \
                 i8_array=[I8(1), I8(-2)], string=\"x\", u16=U16(16), u16_array=[U16(1), U16(2)], u32=U32(32), \
                 u32_array=[U32(1), U32(2)], u64=U64(18446744073709551615), u64_array=[U64(1), U64(2)], u8=U8(8), \
                 u8_array=[U8(1), U8(2)]"
                    .to_string(),
            ],
        );
        Ok(())
    }

    #[test]
    fn test_custom_call_operation_lower_passes_declared_input_layout_to_ffi_handler() -> Result<(), Error> {
        const TARGET: &str = "ryft.test.physical_f32_copy";
        static REGISTRATION: OnceLock<Result<(), ryft_pjrt::Error>> = OnceLock::new();

        // Copies the physical storage of the single `f32` input, in memory order, into the rank-1 `f32` output.
        unsafe extern "C" fn handler(call_frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
            // SAFETY: The XLA runtime passes a call frame that is valid for the duration of this invocation, and the
            // operations below declare an output with as many elements as their input.
            unsafe {
                let Ok(call_frame) = FfiCallFrame::from_c_api(call_frame) else { return std::ptr::null_mut() };
                if call_frame.register_metadata(FfiTypeId::default())
                    || call_frame.stage() != FfiExecutionStage::Execution
                {
                    return std::ptr::null_mut();
                }
                let Ok(api) = call_frame.api() else { return std::ptr::null_mut() };
                let (Ok(FfiInput::Buffer { buffer: input }), Ok(FfiOutput::Buffer { buffer: output })) =
                    (call_frame.input(0), call_frame.output(0))
                else {
                    return FfiError::invalid_argument("expected one input and one output buffer").to_c_api(api);
                };
                let length = output.dimensions().iter().product::<i64>() as usize;
                std::ptr::copy(input.data() as *const f32, output.data() as *mut f32, length);
                std::ptr::null_mut()
            }
        }

        let client = cpu_client(1);
        REGISTRATION
            .get_or_init(|| {
                client.register_ffi_handler(
                    TARGET,
                    &client.platform_name()?,
                    FfiHandler::from(handler as XLA_FFI_Handler),
                    FfiHandlerTraits::NONE,
                )
            })
            .clone()?;
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let values = values_to_bytes(&[1f32, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let column_major = Layout::Tiled(TiledLayout::new(vec![0, 1], Vec::new()));
        let row_major_input = replicated_array(&session, &mesh, DataType::F32, &[2, 3], &values);
        let column_major_input = Array::from_host_buffer(
            &session,
            replicated_f32_type(&mesh, &[2, 3])?.with_layout(column_major.clone()),
            mesh.clone(),
            None,
            values.as_slice(),
        )?;

        // A declared input layout is the buffer contract of the kernel. The backend converts a row-major input to the
        // declared column-major layout before invoking the handler, and passes a column-major input as it is.
        let operation = CustomCallOperation::new(TARGET, vec![replicated_f32_type(&mesh, &[6])?])
            .with_input_layouts([Some(column_major)]);
        let outputs = CustomCall::custom_call(&operation, [&row_major_input])?;
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].copy_to_host()?.elements::<f32>()?, vec![1f32, 4.0, 2.0, 5.0, 3.0, 6.0]);
        let outputs = CustomCall::custom_call(&operation, [&column_major_input])?;
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].copy_to_host()?.elements::<f32>()?, vec![1f32, 4.0, 2.0, 5.0, 3.0, 6.0]);

        // Both an omitted declaration and a `None` entry request row-major storage, even for a column-major input.
        let operation = CustomCallOperation::new(TARGET, vec![replicated_f32_type(&mesh, &[6])?]);
        let outputs = CustomCall::custom_call(&operation, [&column_major_input])?;
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].copy_to_host()?.elements::<f32>()?, vec![1f32, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let outputs = CustomCall::custom_call(&operation.with_input_layouts([None]), [&column_major_input])?;
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].copy_to_host()?.elements::<f32>()?, vec![1f32, 2.0, 3.0, 4.0, 5.0, 6.0]);

        // Aliasing applies to the converted row-major buffer. The handler also permits input and output overlap.
        let operation = CustomCallOperation::new(TARGET, vec![replicated_f32_type(&mesh, &[2, 3])?])
            .with_input_output_alias(0, 0)?;
        let outputs = CustomCall::custom_call(&operation, [&column_major_input])?;
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].copy_to_host()?.elements::<f32>()?, vec![1f32, 2.0, 3.0, 4.0, 5.0, 6.0]);
        Ok(())
    }

    #[test]
    fn test_custom_call_operation_lower_executes_nullary_ffi_handler() -> Result<(), Error> {
        const TARGET: &str = "ryft.test.fill_iota";
        static REGISTRATION: OnceLock<Result<(), ryft_pjrt::Error>> = OnceLock::new();

        // Fills the single rank-1 `f32` output with `0, 1, 2, ...`.
        unsafe extern "C" fn handler(call_frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
            // SAFETY: The XLA runtime passes a call frame that is valid for the duration of this invocation, including
            // the output allocation whose element count its dimensions describe.
            unsafe {
                let Ok(call_frame) = FfiCallFrame::from_c_api(call_frame) else { return std::ptr::null_mut() };
                if call_frame.register_metadata(FfiTypeId::default())
                    || call_frame.stage() != FfiExecutionStage::Execution
                {
                    return std::ptr::null_mut();
                }
                let Ok(api) = call_frame.api() else { return std::ptr::null_mut() };
                if call_frame.input_count() != 0 {
                    return FfiError::invalid_argument("expected no inputs").to_c_api(api);
                }
                let Ok(FfiOutput::Buffer { buffer: output }) = call_frame.output(0) else {
                    return FfiError::invalid_argument("expected one output buffer").to_c_api(api);
                };
                let length = output.dimensions().iter().product::<i64>() as usize;
                let values = std::slice::from_raw_parts_mut(output.data() as *mut f32, length);
                for (index, value) in values.iter_mut().enumerate() {
                    *value = index as f32;
                }
                std::ptr::null_mut()
            }
        }

        let client = cpu_client(1);
        REGISTRATION
            .get_or_init(|| {
                client.register_ffi_handler(
                    TARGET,
                    &client.platform_name()?,
                    FfiHandler::from(handler as XLA_FFI_Handler),
                    FfiHandlerTraits::NONE,
                )
            })
            .clone()?;
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // A call without array inputs binds directly in the session and runs a source kernel that only fills its
        // output.
        let operation = CustomCallOperation::new(TARGET, vec![replicated_f32_type(&mesh, &[4])?]);
        let outputs = operation.call(&session, &[])?;
        let [Value::Array(output)] = outputs.as_slice() else {
            panic!("expected one array output but got {} outputs", outputs.len());
        };
        assert_eq!(output.copy_to_host()?.elements::<f32>()?, vec![0f32, 1.0, 2.0, 3.0]);
        Ok(())
    }

    #[test]
    fn test_custom_call_operation_lower_executes_batched_ffi_handler() -> Result<(), Error> {
        let client = cpu_client(1);
        ensure_add_one_handler_registered(client)?;
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let row_type = replicated_f32_type(&mesh, &[2])?;
        let input = replicated_array(
            &session,
            &mesh,
            DataType::F32,
            &[3, 2],
            &values_to_bytes(&[1.5f32, 2.5, 3.5, 4.5, 5.5, 6.5]),
        );

        // `CustomCallBatching::BroadcastAll` materializes every operand on the batch axis, so the elementwise handler
        // receives one buffer with a leading batch axis in a single call.
        let broadcast_row_type = row_type.clone();
        let output: Array = batch(
            move |row| {
                let operation = CustomCallOperation::new(ADD_ONE_CUSTOM_CALL_TARGET, vec![broadcast_row_type])
                    .with_batching(CustomCallBatching::BroadcastAll);
                Ok(CustomCall::custom_call(&operation, [&row])?.remove(0))
            },
            input.clone(),
            BatchAxis::new(0),
            BatchAxis::new(0),
            None,
        )?;
        assert_eq!(output.copy_to_host()?.elements::<f32>()?, vec![2.5f32, 3.5, 4.5, 5.5, 6.5, 7.5]);

        // `CustomCallBatching::Sequential` stages a `scan` that applies the kernel once per batch item. The eager
        // batching parent is a `ProjectedContext`, which lifts that `scan` and its body region into the array IR
        // family.
        for unroll in [CustomCallUnrolling::Disabled, CustomCallUnrolling::Factor(2), CustomCallUnrolling::Full] {
            let sequential_row_type = row_type.clone();
            let output: Array = batch(
                move |row| {
                    let operation = CustomCallOperation::new(ADD_ONE_CUSTOM_CALL_TARGET, vec![sequential_row_type])
                        .with_batching(CustomCallBatching::Sequential { unroll });
                    Ok(CustomCall::custom_call(&operation, [&row])?.remove(0))
                },
                input.clone(),
                BatchAxis::new(0),
                BatchAxis::new(0),
                None,
            )?;
            assert_eq!(output.copy_to_host()?.elements::<f32>()?, vec![2.5f32, 3.5, 4.5, 5.5, 6.5, 7.5]);
        }
        Ok(())
    }

    #[test]
    fn test_custom_call_operation_lower_inside_manual_region_executes_on_cpu() -> Result<(), Error> {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build()?;
        ensure_add_one_handler_registered(client)?;
        let client_devices = client.addressable_devices()?;
        assert_eq!(client_devices.len(), 2);

        let devices = client_devices.iter().map(Device::from_pjrt).collect::<Result<Vec<_>, _>>()?;
        let device_mesh =
            DeviceMesh::new(LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual)?])?, devices)?;
        let sharding = Sharding::new(device_mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])])?;
        let global_input_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4)]));

        // The custom call executes per shard inside the manual region. Its declared output type is the local shard
        // type, and the lowered `stablehlo.custom_call` appears inside the `sdy.manual_computation` body.
        let traced: TracedProgram<ArrayType, ArrayType> = trace(
            {
                let mesh = device_mesh.logical_mesh().clone();
                let sharding = sharding.clone();
                move |x: ArrayTracer| {
                    shard_map(
                        |local_x: ArrayTracer| {
                            let operation = CustomCallOperation::new(
                                ADD_ONE_CUSTOM_CALL_TARGET,
                                vec![local_x.r#type().into_owned()],
                            );
                            Ok(CustomCall::custom_call(&operation, std::slice::from_ref(&local_x))?.remove(0))
                        },
                        x,
                        mesh.clone(),
                        sharding.clone(),
                        sharding.clone(),
                        ShardMapOptions::new(),
                    )
                    // `trace` takes an infallible function, so a staging error can only fail the test here.
                    .unwrap()
                }
            },
            global_input_type,
        )?;

        let mlir_program = traced.to_rendered_mlir("main", &LoweringOptions::new())?;
        assert_eq!(
            mlir_program,
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=2]>
                  func.func @main(%arg0: tensor<4xf32>) -> (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) {
                    %0 = sdy.manual_computation(%arg0) in_shardings=[<@mesh, [{"x"}]>] out_shardings=[<@mesh, [{"x"}]>] manual_axes={"x"} (%arg1: tensor<2xf32>) {
                      %1 = stablehlo.custom_call @ryft.test.add_one(%arg1) {api_version = 4 : i32, backend_config = {}, operand_layouts = [dense<0> : tensor<1xindex>], result_layouts = [dense<0> : tensor<1xindex>]} : (tensor<2xf32>) -> tensor<2xf32>
                      sdy.return %1 : tensor<2xf32>
                    } : (tensor<4xf32>) -> tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "#},
        );

        let input_buffers = client_devices
            .iter()
            .enumerate()
            .map(|(device_index, device)| {
                let shard_values = [device_index as f32 * 2.0 + 1.0, device_index as f32 * 2.0 + 2.0];
                client.buffer(
                    values_to_bytes::<f32>(&shard_values).as_slice(),
                    BufferType::F32,
                    [2u64],
                    None,
                    device.clone(),
                    None,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let input_array = Array::from_addressable_buffers(
            &session,
            static_sharded_array_type(DataType::F32, &[4], sharding),
            device_mesh,
            None,
            input_buffers,
        )?;
        let program = Program::Mlir { bytecode: mlir_program.into_bytes() };
        let executable = client.compile(&program, &test_compilation_options(client, Some(2)))?;

        let execution_devices = executable.addressable_devices()?;
        assert_eq!(execution_devices.len(), 2);
        let execution_device_ids = execution_devices.iter().map(|device| device.id()).collect::<Result<Vec<_>, _>>()?;
        let execute_arguments = ExecutionArguments::from_arrays(vec![input_array], execution_device_ids.as_slice())?;
        let outputs = executable
            .execute(
                execute_arguments.as_execution_device_inputs(),
                Vec::new(),
                0,
                None,
                Some(file!()),
                None,
                None,
                &[],
            )?
            .block_until_ready()?;

        // Shards are [1, 2] and [3, 4], so the kernel produces [2, 3] and [4, 5] respectively.
        assert_eq!(outputs.len(), execution_device_ids.len());
        for (device_index, output) in outputs.into_iter().enumerate() {
            assert_eq!(output.outputs.len(), 1);
            let output_bytes = output.outputs[0].copy_to_host(None)?.r#await()?;
            assert_eq!(
                values_from_bytes::<f32>(output_bytes.as_slice()),
                vec![device_index as f32 * 2.0 + 2.0, device_index as f32 * 2.0 + 3.0],
            );
        }
        Ok(())
    }

    #[test]
    fn test_custom_call_operation_lower_executes_under_composite_differentiation() -> Result<(), Error> {
        let client = cpu_client(1);
        ensure_add_one_handler_registered(client)?;
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let input = replicated_array(&session, &mesh, DataType::F32, &[2], &values_to_bytes(&[1.5f32, 2.5]));

        // The bare operation rejects differentiation, so a composite supplies its rules. The primal and the forward
        // rule execute the kernel through the projection of the session onto arrays, and the backward rule passes
        // the cotangent through because d(x + 1)/dx is the identity.
        let operation = CustomCallOperation::new(ADD_ONE_CUSTOM_CALL_TARGET, vec![replicated_f32_type(&mesh, &[2])?]);
        let function = Composite::from_custom_call(operation.clone()).with_vjp(
            move |inputs: Vec<DomainTracer<ProjectedContext<Session, ArrayType>>>| {
                Ok((CustomCall::custom_call(&operation, &inputs)?, ()))
            },
            |(), cotangents| Ok(cotangents),
        );
        let (value, gradient) = differentiate_at(input)
            // The differentiated function is infallible, so a failing call can only fail the test here.
            .value_and_gradient(|x| {
                function.call(vec![x]).unwrap().remove(0).reduce(&[0], ReductionKind::Sum).unwrap()
            })?;
        assert_eq!(value.copy_to_host()?.elements::<f32>()?, vec![6f32]);
        assert_eq!(gradient.copy_to_host()?.elements::<f32>()?, vec![1f32, 1.0]);
        Ok(())
    }

    #[test]
    fn test_custom_call_operation_lower_in_parent() -> Result<(), Error> {
        // An array IR custom call receives its declared extent as trailing scalar SSA metadata, but only the array
        // operand enters the FFI call, as its static buffer at the bound. An alias continues to refer to that leading
        // operand, and the static aliased result is refined with the trailing logical extent after the call.
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(9))?);
        let dynamic_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(extent)]));
        let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(dynamic_type.clone().into());
        let extent =
            builder.add_instruction(DimensionSizeOperation::new(&dynamic_type, 0)?, Vec::new(), vec![input], None)?[0];
        let operation =
            CustomCallOperation::new("ryft.test.dynamic", vec![dynamic_type.clone()]).with_input_output_alias(0, 0)?;
        let output = builder.add_instruction(operation, Vec::new(), vec![input, extent], None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        let module = program.to_rendered_mlir("main", &LoweringOptions::new())?;

        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<8xf32>, %arg1: tensor<i32>) -> (tensor<?xf32, #stablehlo.bounds<8>>, tensor<i64>) {
                    %0 = stablehlo.set_dimension_size %arg0, %arg1, dim = 0 : (tensor<8xf32>, tensor<i32>) -> tensor<?xf32, #stablehlo.bounds<8>>
                    %1 = stablehlo.get_dimension_size %0, dim = 0 : (tensor<?xf32, #stablehlo.bounds<8>>) -> tensor<i32>
                    %2 = stablehlo.convert %1 : (tensor<i32>) -> tensor<i64>
                    %c = stablehlo.constant dense<8> : tensor<i32>
                    %3 = stablehlo.set_dimension_size %0, %c, dim = 0 : (tensor<?xf32, #stablehlo.bounds<8>>, tensor<i32>) -> tensor<8xf32>
                    %4 = stablehlo.custom_call @ryft.test.dynamic(%3) {api_version = 4 : i32, backend_config = {}, operand_layouts = [dense<0> : tensor<1xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>], result_layouts = [dense<0> : tensor<1xindex>]} : (tensor<8xf32>) -> tensor<8xf32>
                    %5 = stablehlo.convert %2 : (tensor<i64>) -> tensor<i32>
                    %6 = stablehlo.set_dimension_size %4, %5, dim = 0 : (tensor<8xf32>, tensor<i32>) -> tensor<?xf32, #stablehlo.bounds<8>>
                    %7 = stablehlo.get_dimension_size %6, dim = 0 : (tensor<?xf32, #stablehlo.bounds<8>>) -> tensor<i32>
                    %8 = stablehlo.convert %7 : (tensor<i32>) -> tensor<i64>
                    return %6, %8 : tensor<?xf32, #stablehlo.bounds<8>>, tensor<i64>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_custom_call_operation_lower_in_parent_invalid_alias() -> Result<(), Error> {
        // In programs, core type inference rejects an alias to a missing input or output through
        // `validate_configuration`. A direct lowering call skips that and reaches the check of the lowering itself.
        let mlir_context = MlirContext::new();
        let location = mlir_context.unknown_location();
        let module = mlir_context.module(location)?;
        let mut context: LoweringContext =
            LoweringContext::new(ProgramLoweringContext::new(), module.body()?, location.as_ref());
        let output_type = test_matrix_type(2, 3);
        let operation =
            CustomCallOperation::new("ryft.test.alias", vec![output_type.clone()]).with_input_output_alias(3, 0)?;
        assert!(matches!(
            operation.lower_in_parent(&mut context, &[], &[], &[Type::Array(output_type)]),
            Err(Error::Lowering(LoweringError::UnsupportedOperation { operation, reason }))
                if operation == CUSTOM_CALL_OPERATION_NAME
                    && reason == "`custom_call` alias `3->0` does not connect an array input and an array output",
        ));
        Ok(())
    }

    #[test]
    fn test_custom_call_operation_lower_in_parent_executes_on_bound_buffer() -> Result<(), Error> {
        const TARGET: &str = "ryft.test.increment_bound_buffer";
        static OPERAND_LENGTH: AtomicUsize = AtomicUsize::new(0);
        static REGISTRATION: OnceLock<Result<(), ryft_pjrt::Error>> = OnceLock::new();

        unsafe extern "C" fn handler(raw: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
            // SAFETY: XLA passes a valid call frame for the duration of this invocation.
            unsafe { increment_f64_buffer(raw, &OPERAND_LENGTH) }
        }

        let client = cpu_client(1);
        REGISTRATION
            .get_or_init(|| {
                client.register_ffi_handler(
                    TARGET,
                    &client.platform_name()?,
                    FfiHandler::from(handler as XLA_FFI_Handler),
                    FfiHandlerTraits::NONE,
                )
            })
            .clone()?;

        // A bounded dynamic aliased input reaches the handler as its static buffer at the bound, and the aliased
        // output regains the input's runtime extent after the call.
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(9))?);
        let dynamic_type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Dynamic(extent)]));
        let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(dynamic_type.clone().into());
        let extent =
            builder.add_instruction(DimensionSizeOperation::new(&dynamic_type, 0)?, Vec::new(), vec![input], None)?[0];
        let operation = CustomCallOperation::new(TARGET, vec![dynamic_type]).with_input_output_alias(0, 0)?;
        let output = builder.add_instruction(operation, Vec::new(), vec![input, extent], None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        let input = MixedValue::Array((1..=8).map(f64::from).collect(), vec![8]);
        assert_eq!(
            execute_mixed_program(client, &program, &[input], &[3], None)?,
            vec![MixedValue::Array(vec![2.0, 3.0, 4.0], vec![3]), MixedValue::Dimension(3)],
        );
        assert_eq!(OPERAND_LENGTH.load(Ordering::SeqCst), 8);
        Ok(())
    }

    #[test]
    fn test_custom_call_operation_lower_in_parent_unbounded_input() -> Result<(), Error> {
        // An unbounded dynamic input has no static buffer that could cross the foreign boundary.
        let size = DimensionVariable::new("size", DimensionBounds::unbounded());
        let input_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(size)]));
        let output_type = ArrayType::new_static(DataType::F32, [2]);
        let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(input_type.clone().into());
        let operation = CustomCallOperation::new("ryft.test.unbounded", vec![output_type.clone()]);
        let output = builder.add_instruction(operation, Vec::new(), vec![input], None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        assert!(matches!(
            program.to_rendered_mlir("main", &LoweringOptions::new()),
            Err(Error::Lowering(LoweringError::UnsupportedOperation { reason, .. }))
                if reason
                    == "`custom_call` input dimension `size` needs a finite upper bound for physical buffer \
                        allocation",
        ));
        Ok(())
    }

    #[test]
    fn test_custom_call_operation_lower_in_parent_exact_output_extent() -> Result<(), Error> {
        // An exact extent refines the declared dynamic output axis to a static one, so the call allocates that exact
        // extent and its redundant extent input does not refine the output.
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(9))?);
        let dynamic_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(extent.clone())]));
        let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
        let extent = builder.add_constant(Constant::Dimension(DimensionValue::new(DimensionType::from(extent), 3)?));
        let operation = CustomCallOperation::new("ryft.test.exact", vec![dynamic_type]);
        let output = builder.add_instruction(operation, Vec::new(), vec![extent], None)?[0];
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![], vec![Placeholder])?;
        let output_type = ArrayType::new_static(DataType::F32, [3]);
        assert_eq!(program.output_types(), vec![Type::Array(output_type.clone())]);
        let module = program.to_rendered_mlir("main", &LoweringOptions::new())?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main() -> tensor<3xf32> {
                    %0 = stablehlo.custom_call @ryft.test.exact() {api_version = 4 : i32, backend_config = {}, operand_layouts = [], result_layouts = [dense<0> : tensor<1xindex>]} : () -> tensor<3xf32>
                    return %0 : tensor<3xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_custom_call_operation_lower_in_parent_mixed_extents_dynamic_alias() -> Result<(), Error> {
        // The mixed output needs a guard, while the independent aliased output shares the static operand buffer at the
        // bound of its dynamic input. The unreachable branch forwards that buffer, and the logical extent is
        // reattached after the conditional.
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(9))?);
        let size = DimensionVariable::new("size", DimensionBounds::new(1, Some(9))?);
        let alias_type = ArrayType::new(DataType::F32, Shape::new(vec![extent.into()]));
        let mixed_type = ArrayType::new(DataType::F32, Shape::new(vec![size.clone().into(), size.clone().into()]));
        let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(alias_type.clone().into());
        let symbolic = builder.add_input(DimensionType::from(size).into());
        let alias_extent =
            builder.add_instruction(DimensionSizeOperation::new(&alias_type, 0)?, Vec::new(), vec![input], None)?[0];
        let exact = builder.add_constant(Constant::Dimension(DimensionValue::constant(3)?));
        let operation = CustomCallOperation::new("ryft.test.dynamic_guard", vec![alias_type.clone(), mixed_type])
            .with_effect_class(EffectClass::OrderedIo)
            .with_input_output_alias(0, 0)?;
        let outputs = builder
            .add_instruction(operation, Vec::new(), vec![input, alias_extent, symbolic, exact], None)?
            .to_vec();
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder; 2], vec![Placeholder; 2])?;
        let lowered = program.to_mlir(
            "main",
            &LoweringOptions::new()
                .with_input_types(&vec![alias_type.clone(), ArrayType::scalar(DataType::I64)])
                .with_output_types(&vec![alias_type, ArrayType::new_static(DataType::F32, [3, 3])]),
        )?;
        let (stable_hlo, boundary_mapping, runtime_requirements) = lowered.into_parts();
        assert_eq!(runtime_requirements.as_ref(), &[RuntimeRequirement::builtin("ryft.assert")]);
        // This direct lowering fixture has no ordered boundary slot and needs no transport admission.
        assert!(!boundary_mapping.has_ordered_io());
        assert!(boundary_mapping.requires_assertion_handler());
        let module = stable_hlo;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<8xf32>, %arg1: tensor<i64>, %arg2: tensor<i32>) -> (tensor<?xf32, #stablehlo.bounds<8>>, tensor<3x3xf32>, tensor<i64>) {
                    %0 = stablehlo.set_dimension_size %arg0, %arg2, dim = 0 : (tensor<8xf32>, tensor<i32>) -> tensor<?xf32, #stablehlo.bounds<8>>
                    %1 = stablehlo.get_dimension_size %0, dim = 0 : (tensor<?xf32, #stablehlo.bounds<8>>) -> tensor<i32>
                    %2 = stablehlo.convert %1 : (tensor<i32>) -> tensor<i64>
                    %c = stablehlo.constant dense<3> : tensor<i64>
                    %3 = stablehlo.compare EQ, %arg1, %c, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %4 = stablehlo.after_all  : !stablehlo.token
                    %5 = stablehlo.custom_call @ryft.assert(%3, %arg1, %4) {api_version = 4 : i32, backend_config = {kind = "generic", label_0 = "size", label_count = 1 : i64, message = "input dimension `size` expected 3"}, has_side_effect = true} : (tensor<i1>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                    %c_0 = stablehlo.constant dense<8> : tensor<i32>
                    %6 = stablehlo.set_dimension_size %0, %c_0, dim = 0 : (tensor<?xf32, #stablehlo.bounds<8>>, tensor<i32>) -> tensor<8xf32>
                    %7 = stablehlo.after_all  : !stablehlo.token
                    %8:3 = "stablehlo.if"(%3) ({
                      %13:3 = stablehlo.custom_call @ryft.test.dynamic_guard(%6, %7) {api_version = 4 : i32, backend_config = {}, has_side_effect = true, operand_layouts = [dense<0> : tensor<1xindex>, dense<> : tensor<0xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>], result_layouts = [dense<0> : tensor<1xindex>, dense<[1, 0]> : tensor<2xindex>, dense<> : tensor<0xindex>]} : (tensor<8xf32>, !stablehlo.token) -> (tensor<8xf32>, tensor<3x3xf32>, !stablehlo.token)
                      stablehlo.return %13#0, %13#1, %13#2 : tensor<8xf32>, tensor<3x3xf32>, !stablehlo.token
                    }, {
                      %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                      %13 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<3x3xf32>
                      stablehlo.return %6, %13, %7 : tensor<8xf32>, tensor<3x3xf32>, !stablehlo.token
                    }) : (tensor<i1>) -> (tensor<8xf32>, tensor<3x3xf32>, !stablehlo.token)
                    %9 = stablehlo.convert %2 : (tensor<i64>) -> tensor<i32>
                    %10 = stablehlo.set_dimension_size %8#0, %9, dim = 0 : (tensor<8xf32>, tensor<i32>) -> tensor<?xf32, #stablehlo.bounds<8>>
                    %11 = stablehlo.get_dimension_size %10, dim = 0 : (tensor<?xf32, #stablehlo.bounds<8>>) -> tensor<i32>
                    %12 = stablehlo.convert %11 : (tensor<i32>) -> tensor<i64>
                    return %10, %8#1, %12 : tensor<?xf32, #stablehlo.bounds<8>>, tensor<3x3xf32>, tensor<i64>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_custom_call_operation_lower_in_parent_mixed_extents_effect_tokens() -> Result<(), Error> {
        // The guarded call threads the token of its effect class through both conditional branches. An ordered
        // assertion call continues the chain of the extent assertion, while device ordered I/O shares the ordered I/O
        // chain.
        for (effect, expected) in [
            (
                EffectClass::OrderedAssertion,
                indoc! {r#"
                    module {
                      func.func @main(%arg0: tensor<i64>) -> tensor<3x3xf64> {
                        %c = stablehlo.constant dense<3> : tensor<i64>
                        %0 = stablehlo.compare EQ, %arg0, %c, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                        %1 = stablehlo.after_all  : !stablehlo.token
                        %2 = stablehlo.custom_call @ryft.assert(%0, %arg0, %1) {api_version = 4 : i32, backend_config = {kind = "generic", label_0 = "size", label_count = 1 : i64, message = "input dimension `size` expected 3"}, has_side_effect = true} : (tensor<i1>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                        %3:2 = "stablehlo.if"(%0) ({
                          %4:2 = stablehlo.custom_call @ryft.test.guarded(%2) {api_version = 4 : i32, backend_config = {}, has_side_effect = true, operand_layouts = [dense<> : tensor<0xindex>], result_layouts = [dense<[1, 0]> : tensor<2xindex>, dense<> : tensor<0xindex>]} : (!stablehlo.token) -> (tensor<3x3xf64>, !stablehlo.token)
                          stablehlo.return %4#0, %4#1 : tensor<3x3xf64>, !stablehlo.token
                        }, {
                          %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                          %4 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f64>) -> tensor<3x3xf64>
                          stablehlo.return %4, %2 : tensor<3x3xf64>, !stablehlo.token
                        }) : (tensor<i1>) -> (tensor<3x3xf64>, !stablehlo.token)
                        return %3#0 : tensor<3x3xf64>
                      }
                    }
                "#},
            ),
            (
                EffectClass::DeviceOrderedIo,
                indoc! {r#"
                    module {
                      func.func @main(%arg0: tensor<i64>) -> tensor<3x3xf64> {
                        %c = stablehlo.constant dense<3> : tensor<i64>
                        %0 = stablehlo.compare EQ, %arg0, %c, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                        %1 = stablehlo.after_all  : !stablehlo.token
                        %2 = stablehlo.custom_call @ryft.assert(%0, %arg0, %1) {api_version = 4 : i32, backend_config = {kind = "generic", label_0 = "size", label_count = 1 : i64, message = "input dimension `size` expected 3"}, has_side_effect = true} : (tensor<i1>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                        %3 = stablehlo.after_all  : !stablehlo.token
                        %4:2 = "stablehlo.if"(%0) ({
                          %5:2 = stablehlo.custom_call @ryft.test.guarded(%3) {api_version = 4 : i32, backend_config = {}, has_side_effect = true, operand_layouts = [dense<> : tensor<0xindex>], result_layouts = [dense<[1, 0]> : tensor<2xindex>, dense<> : tensor<0xindex>]} : (!stablehlo.token) -> (tensor<3x3xf64>, !stablehlo.token)
                          stablehlo.return %5#0, %5#1 : tensor<3x3xf64>, !stablehlo.token
                        }, {
                          %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                          %5 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f64>) -> tensor<3x3xf64>
                          stablehlo.return %5, %3 : tensor<3x3xf64>, !stablehlo.token
                        }) : (tensor<i1>) -> (tensor<3x3xf64>, !stablehlo.token)
                        return %4#0 : tensor<3x3xf64>
                      }
                    }
                "#},
            ),
        ] {
            let size = DimensionVariable::new("size", DimensionBounds::new(0, Some(9))?);
            let output_type = ArrayType::new(DataType::F64, Shape::new(vec![size.clone().into(), size.clone().into()]));
            let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
            let symbolic = builder.add_input(DimensionType::from(size).into());
            let exact = builder.add_constant(Constant::Dimension(DimensionValue::constant(3)?));
            let operation = CustomCallOperation::new("ryft.test.guarded", vec![output_type]).with_effect_class(effect);
            let output = builder.add_instruction(operation, Vec::new(), vec![symbolic, exact], None)?[0];
            let program =
                builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
            let module = program.to_rendered_mlir(
                "main",
                &LoweringOptions::new()
                    .with_input_types(&vec![ArrayType::scalar(DataType::I64)])
                    .with_output_types(&vec![ArrayType::new_static(DataType::F64, [3, 3])]),
            )?;
            assert_eq!(module, expected, "{effect:?}");
        }
        Ok(())
    }

    #[test]
    fn test_custom_call_operation_lower_in_parent_mixed_extents_memory_placement() -> Result<(), Error> {
        // The unreachable placeholder matches the unannotated result of the guarded call, even when the declared
        // output has a non-default memory placement. That placement is applied once, to the result of the conditional.
        let size = DimensionVariable::new("size", DimensionBounds::new(0, Some(9))?);
        let output_type = ArrayType::new(DataType::F64, Shape::new(vec![size.clone().into(), size.clone().into()]))
            .with_memory(Memory::Host { pinned: true });
        let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
        let symbolic = builder.add_input(DimensionType::from(size).into());
        let exact = builder.add_constant(Constant::Dimension(DimensionValue::constant(3)?));
        let operation = CustomCallOperation::new("ryft.test.guarded", vec![output_type]);
        let output = builder.add_instruction(operation, Vec::new(), vec![symbolic, exact], None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        let module =
            program.to_rendered_mlir(
                "main",
                &LoweringOptions::new().with_input_types(&vec![ArrayType::scalar(DataType::I64)]).with_output_types(
                    &vec![ArrayType::new_static(DataType::F64, [3, 3]).with_memory(Memory::Host { pinned: true })],
                ),
            )?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<i64>) -> (tensor<3x3xf64> {mhlo.memory_kind = "pinned_host"}) {
                    %c = stablehlo.constant dense<3> : tensor<i64>
                    %0 = stablehlo.compare EQ, %arg0, %c, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %1 = stablehlo.after_all  : !stablehlo.token
                    %2 = stablehlo.custom_call @ryft.assert(%0, %arg0, %1) {api_version = 4 : i32, backend_config = {kind = "generic", label_0 = "size", label_count = 1 : i64, message = "input dimension `size` expected 3"}, has_side_effect = true} : (tensor<i1>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                    %3 = "stablehlo.if"(%0) ({
                      %5 = stablehlo.custom_call @ryft.test.guarded() {api_version = 4 : i32, backend_config = {}, operand_layouts = [], result_layouts = [dense<[1, 0]> : tensor<2xindex>]} : () -> tensor<3x3xf64>
                      stablehlo.return %5 : tensor<3x3xf64>
                    }, {
                      %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                      %5 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f64>) -> tensor<3x3xf64>
                      stablehlo.return %5 : tensor<3x3xf64>
                    }) : (tensor<i1>) -> tensor<3x3xf64>
                    %4 = stablehlo.custom_call @annotate_device_placement(%3) {backend_config = "", has_side_effect = true, mhlo.frontend_attributes = {_xla_buffer_placement = "pinned_host"}} : (tensor<3x3xf64>) -> tensor<3x3xf64>
                    return %4 : tensor<3x3xf64>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_custom_call_operation_lower_in_parent_mixed_extents_fp6_output() -> Result<(), Error> {
        // XLA aborts on any `FP6` constant, so the unreachable placeholder of a guarded `FP6` output converts an `f32`
        // zero behind an optimization barrier, and the module compiles.
        let size = DimensionVariable::new("size", DimensionBounds::new(0, Some(9))?);
        let output_type =
            ArrayType::new(DataType::F6E2M3FN, Shape::new(vec![size.clone().into(), size.clone().into()]));
        let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
        let symbolic = builder.add_input(DimensionType::from(size).into());
        let exact = builder.add_constant(Constant::Dimension(DimensionValue::constant(3)?));
        let operation = CustomCallOperation::new(ADD_ONE_CUSTOM_CALL_TARGET, vec![output_type]);
        let output = builder.add_instruction(operation, Vec::new(), vec![symbolic, exact], None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        let module = program.to_rendered_mlir(
            "main",
            &LoweringOptions::new()
                .with_input_types(&vec![ArrayType::scalar(DataType::I64)])
                .with_output_types(&vec![ArrayType::new_static(DataType::F6E2M3FN, [3, 3])]),
        )?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<i64>) -> tensor<3x3xf6E2M3FN> {
                    %c = stablehlo.constant dense<3> : tensor<i64>
                    %0 = stablehlo.compare EQ, %arg0, %c, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %1 = stablehlo.after_all  : !stablehlo.token
                    %2 = stablehlo.custom_call @ryft.assert(%0, %arg0, %1) {api_version = 4 : i32, backend_config = {kind = "generic", label_0 = "size", label_count = 1 : i64, message = "input dimension `size` expected 3"}, has_side_effect = true} : (tensor<i1>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                    %3 = "stablehlo.if"(%0) ({
                      %4 = stablehlo.custom_call @ryft.test.add_one() {api_version = 4 : i32, backend_config = {}, operand_layouts = [], result_layouts = [dense<[1, 0]> : tensor<2xindex>]} : () -> tensor<3x3xf6E2M3FN>
                      stablehlo.return %4 : tensor<3x3xf6E2M3FN>
                    }, {
                      %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                      %4 = stablehlo.optimization_barrier %cst : tensor<f32>
                      %5 = stablehlo.convert %4 : (tensor<f32>) -> tensor<f6E2M3FN>
                      %6 = stablehlo.broadcast_in_dim %5, dims = [] : (tensor<f6E2M3FN>) -> tensor<3x3xf6E2M3FN>
                      stablehlo.return %6 : tensor<3x3xf6E2M3FN>
                    }) : (tensor<i1>) -> tensor<3x3xf6E2M3FN>
                    return %3 : tensor<3x3xf6E2M3FN>
                  }
                }
            "#},
        );
        let client = cpu_client(1);
        ensure_assertion_handler_is_registered(client)?;
        ensure_add_one_handler_registered(client)?;
        client.compile(&Program::Mlir { bytecode: module.into_bytes() }, &test_compilation_options(client, None))?;
        Ok(())
    }

    #[test]
    fn test_custom_call_operation_lower_in_parent_mixed_extents_validate_before_foreign_effects() -> Result<(), Error> {
        const TARGET: &str = "ryft.test.validated_nullary_extent";
        static CALLS: AtomicUsize = AtomicUsize::new(0);
        static REGISTRATION: OnceLock<Result<(), ryft_pjrt::Error>> = OnceLock::new();

        /// Records execution of the nullary foreign call and initializes its `f64` result buffers.
        unsafe extern "C" fn handler(raw: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
            // SAFETY: XLA provides a valid call frame and result allocation for this invocation.
            unsafe {
                let Ok(frame) = FfiCallFrame::from_c_api(raw) else { return std::ptr::null_mut() };
                if frame.register_metadata(FfiTypeId::default()) || frame.stage() != FfiExecutionStage::Execution {
                    return std::ptr::null_mut();
                }
                let Ok(api) = frame.api() else { return std::ptr::null_mut() };
                for output in frame.outputs() {
                    let buffer = match output {
                        Ok(FfiOutput::Buffer { buffer }) => buffer,
                        Err(error) => return error.to_c_api(api),
                    };
                    if buffer.element_type() == FfiBufferType::Token {
                        continue;
                    }
                    if buffer.element_type() != FfiBufferType::F64 {
                        return FfiError::invalid_argument("expected an `f64` result buffer").to_c_api(api);
                    }
                    let Some(length) = buffer
                        .dimensions()
                        .iter()
                        .try_fold(1usize, |length, &extent| length.checked_mul(usize::try_from(extent).ok()?))
                    else {
                        return FfiError::invalid_argument("invalid result buffer extents").to_c_api(api);
                    };
                    if length > 0 && buffer.data().is_null() {
                        return FfiError::invalid_argument("null result buffer data").to_c_api(api);
                    }
                    for index in 0..length {
                        *(buffer.data() as *mut f64).add(index) = 7.0;
                    }
                }
                CALLS.fetch_add(1, Ordering::SeqCst);
                std::ptr::null_mut()
            }
        }

        // The counting handler writes its results through host pointers, so this test always runs on the CPU client
        // rather than on the configured execution platform, whose result buffers may live in device memory.
        let client = cpu_client(1);
        ensure_assertion_handler_is_registered(client)?;
        REGISTRATION
            .get_or_init(|| {
                client.register_ffi_handler(
                    TARGET,
                    &client.platform_name()?,
                    FfiHandler::from(handler as XLA_FFI_Handler),
                    FfiHandlerTraits::NONE,
                )
            })
            .clone()?;
        for exact_first in [false, true] {
            for effect in [
                None,
                Some(EffectClass::UnorderedIo),
                Some(EffectClass::OrderedAssertion),
                Some(EffectClass::OrderedIo),
                Some(EffectClass::DeviceOrderedIo),
            ] {
                let size = DimensionVariable::new("size", DimensionBounds::new(0, Some(9))?);
                let output_type =
                    ArrayType::new(DataType::F64, Shape::new(vec![size.clone().into(), size.clone().into()]));
                let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
                let symbolic = builder.add_input(DimensionType::from(size).into());
                let exact = builder.add_constant(Constant::Dimension(DimensionValue::constant(3)?));
                let inputs = if exact_first { vec![exact, symbolic] } else { vec![symbolic, exact] };
                let operation = CustomCallOperation::new(TARGET, vec![output_type]);
                let operation = match effect {
                    Some(effect) => operation.with_effect_class(effect),
                    None => operation,
                };
                let output = builder.add_instruction(operation, Vec::new(), inputs, None)?[0];
                let program = builder.build::<Vec<Constant>, Vec<Constant>>(
                    vec![output],
                    vec![Placeholder],
                    vec![Placeholder],
                )?;
                let before = CALLS.load(Ordering::SeqCst);
                assert_eq!(
                    execute_mixed_program(client, &program, &[MixedValue::Dimension(3)], &[], None)?,
                    vec![MixedValue::Array(vec![7.0; 9], vec![3, 3])],
                );
                assert_eq!(CALLS.load(Ordering::SeqCst), before + 1);
                let error = execute_mixed_program(client, &program, &[MixedValue::Dimension(4)], &[], None)
                    .unwrap_err()
                    .to_string();
                assert!(error.contains("input dimension `size` expected 3"), "{error}");
                assert_eq!(CALLS.load(Ordering::SeqCst), before + 1);
            }
        }
        // A guarded call forwards its aliased input buffer from the unreachable branch. A valid extent runs the call
        // on that buffer, while an invalid one fails before the call runs.
        let size = DimensionVariable::new("size", DimensionBounds::new(0, Some(9))?);
        let alias_type = ArrayType::new_static(DataType::F64, [4]);
        let mixed_type = ArrayType::new(DataType::F64, Shape::new(vec![size.clone().into(), size.clone().into()]));
        let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(alias_type.clone().into());
        let symbolic = builder.add_input(DimensionType::from(size).into());
        let exact = builder.add_constant(Constant::Dimension(DimensionValue::constant(3)?));
        let operation = CustomCallOperation::new(TARGET, vec![alias_type, mixed_type])
            .with_effect_class(EffectClass::OrderedIo)
            .with_input_output_alias(0, 0)?;
        let outputs = builder.add_instruction(operation, Vec::new(), vec![input, symbolic, exact], None)?.to_vec();
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder; 2], vec![Placeholder; 2])?;
        let input = MixedValue::Array(vec![1.0, 2.0, 3.0, 4.0], vec![4]);
        let before = CALLS.load(Ordering::SeqCst);
        assert_eq!(
            execute_mixed_program(client, &program, &[input.clone(), MixedValue::Dimension(3)], &[], None)?,
            vec![MixedValue::Array(vec![7.0; 4], vec![4]), MixedValue::Array(vec![7.0; 9], vec![3, 3])],
        );
        assert_eq!(CALLS.load(Ordering::SeqCst), before + 1);
        let error = execute_mixed_program(client, &program, &[input, MixedValue::Dimension(4)], &[], None)
            .unwrap_err()
            .to_string();
        assert!(error.contains("input dimension `size` expected 3"), "{error}");
        assert_eq!(CALLS.load(Ordering::SeqCst), before + 1);
        Ok(())
    }

    #[test]
    fn test_custom_call_operation_lower_in_parent_runtime_requirements() -> Result<(), Error> {
        let array_type = test_matrix_type(2, 3);
        let first = RuntimeRequirement::new("test.first", 2)?;
        let second = RuntimeRequirement::new("test.second", 1)?;
        let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(array_type.clone().into());
        let operation = CustomCallOperation::new("ryft.test.runtime", vec![array_type.clone()])
            .with_attribute("scale", 2i64)
            .with_attribute(
                "nested",
                CustomCallAttribute::Dictionary(vec![(
                    RUNTIME_REQUIREMENTS_ATTRIBUTE.to_string(),
                    "foreign-metadata".into(),
                )]),
            )
            .with_runtime_requirements([second.clone(), first.clone(), first.clone()])?;
        let intermediate = builder.add_instruction(operation, Vec::new(), vec![input], None)?[0];
        let operation = CustomCallOperation::new("ryft.test.runtime", vec![array_type.clone()])
            .with_runtime_requirements([second.clone()])?;
        let output = builder.add_instruction(operation, Vec::new(), vec![intermediate], None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        let lowered = program.to_mlir("main", &LoweringOptions::new())?;

        let (stable_hlo, _, runtime_requirements) = lowered.into_parts();
        assert_eq!(runtime_requirements.as_ref(), &[first, second]);
        assert_eq!(
            stable_hlo,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32> {
                    %0 = stablehlo.custom_call @ryft.test.runtime(%arg0) {api_version = 4 : i32, backend_config = \
                        {nested = {ryft.runtime.requirements = \"foreign-metadata\"}, scale = 2 : i64}, \
                        operand_layouts = [dense<[1, 0]> : tensor<2xindex>], result_layouts = [dense<[1, 0]> : \
                        tensor<2xindex>]} : (tensor<2x3xf32>) -> tensor<2x3xf32>
                    %1 = stablehlo.custom_call @ryft.test.runtime(%0) {api_version = 4 : i32, backend_config = {}, \
                        operand_layouts = [dense<[1, 0]> : tensor<2xindex>], result_layouts = [dense<[1, 0]> : \
                        tensor<2xindex>]} : (tensor<2x3xf32>) -> tensor<2x3xf32>
                    return %1 : tensor<2x3xf32>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_custom_call_operation_lower_in_parent_conflicting_runtime_requirements() -> Result<(), Error> {
        let array_type = test_matrix_type(2, 3);
        let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
        let mut output = builder.add_input(array_type.clone().into());
        for version in [1, 2] {
            let operation = CustomCallOperation::new("ryft.test.runtime", vec![array_type.clone()])
                .with_runtime_requirements([RuntimeRequirement::new("test.runtime", version)?])?;
            output = builder.add_instruction(operation, Vec::new(), vec![output], None)?[0];
        }
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;

        assert!(matches!(
            program.to_mlir("main", &LoweringOptions::new()),
            Err(Error::Runtime(RuntimeError::ConflictingRequirements { identifier })) if identifier == "test.runtime",
        ));
        Ok(())
    }

    #[test]
    fn test_custom_call_layout() {
        assert_eq!(custom_call_layout(&ArrayType::scalar(DataType::F32)), Ok(Vec::new()));
        let tensor = ArrayType::new_static(DataType::F32, [2, 3, 4]);
        assert_eq!(custom_call_layout(&tensor), Ok(vec![2, 1, 0]));
        let permuted = tensor.clone().with_layout(Some(TiledLayout::new(vec![0, 2, 1], Vec::new()).into()));
        assert_eq!(custom_call_layout(&permuted), Ok(vec![0, 2, 1]));

        let strided = test_matrix_type(2, 3).with_layout(Some(StridedLayout::new(vec![12, 4]).into()));
        let tiled = test_matrix_type(2, 3)
            .with_layout(Some(TiledLayout::new(vec![1, 0], vec![Tile::new(vec![TileDimension::Sized(2)])]).into()));
        let wrong_rank = test_matrix_type(2, 3).with_layout(Some(TiledLayout::new(vec![0], Vec::new()).into()));
        let out_of_bounds = test_matrix_type(2, 3).with_layout(Some(TiledLayout::new(vec![0, 2], Vec::new()).into()));
        let duplicate = test_matrix_type(2, 3).with_layout(Some(TiledLayout::new(vec![0, 0], Vec::new()).into()));
        for (array_type, expected_reason) in [
            (strided, "`custom_call` with strided array layout `strided{12,4}`"),
            (tiled, "`custom_call` with tiled array layout `tiled{1,0:T(2)}`"),
            (
                wrong_rank,
                "`custom_call` with invalid array layout `tiled{0}` for rank-2 type `f32[2, 3][layout=tiled{0}]`",
            ),
            (
                out_of_bounds,
                "`custom_call` with invalid array layout `tiled{0,2}` for rank-2 type `f32[2, 3][layout=tiled{0,2}]`",
            ),
            (
                duplicate,
                "`custom_call` with invalid array layout `tiled{0,0}` for rank-2 type `f32[2, 3][layout=tiled{0,0}]`",
            ),
        ] {
            assert!(matches!(
                custom_call_layout(&array_type),
                Err(Error::Lowering(LoweringError::UnsupportedOperation { operation, reason }))
                    if operation == CUSTOM_CALL_OPERATION_NAME && reason == expected_reason,
            ));
        }
    }

    #[test]
    fn test_custom_call_physical_type() -> Result<(), Error> {
        // Bounded dynamic dimensions widen to their inclusive upper bound, and static dimensions are unchanged.
        let bounded = DimensionVariable::new("size", DimensionBounds::new(0, Some(5))?);
        let r#type = ArrayType::new(DataType::F32, Shape::new(vec![bounded.into(), Dimension::Static(2)]));
        assert_eq!(custom_call_physical_type(&r#type, "output")?, ArrayType::new_static(DataType::F32, [4, 2]));

        let unbounded = DimensionVariable::new("size", DimensionBounds::unbounded());
        let r#type = ArrayType::new(DataType::F32, Shape::new(vec![unbounded.into()]));
        assert!(matches!(
            custom_call_physical_type(&r#type, "output"),
            Err(Error::Lowering(LoweringError::UnsupportedOperation { operation, reason }))
                if operation == CUSTOM_CALL_OPERATION_NAME
                    && reason
                        == "`custom_call` output dimension `size` needs a finite upper bound for physical buffer \
                            allocation",
        ));
        Ok(())
    }

    #[test]
    fn test_lower_custom_call() -> Result<(), Error> {
        // An ordered call threads the token of its effect class as a trailing operand and result with empty layouts,
        // and leaves the result token as the current one. A `None` input layout declaration requests row-major
        // storage even for an input whose type is column-major, an output without a layout is row-major, and an
        // output with a dense tiled layout keeps its order. An alias between two of several results names its tuple
        // index, and runtime requirements stay out of the foreign attributes.
        let mlir_context = MlirContext::new();
        let location = mlir_context.unknown_location().as_ref();
        let module = mlir_context.module(location)?;
        let mut block = module.body()?;
        let column_major_type =
            test_matrix_type(2, 3).with_layout(Some(TiledLayout::new(vec![0, 1], Vec::new()).into()));
        let input = column_major_type.lower_i64_splat(0, &mut block, location)?;
        let operation =
            CustomCallOperation::new("ryft.test.layouts", vec![test_matrix_type(2, 3), column_major_type.clone()])
                .with_attribute("scale", 2i64)
                .with_input_layouts([None])
                .with_input_output_alias(0, 0)?
                .with_effect_class(EffectClass::DeviceOrderedIo)
                .with_runtime_requirements([RuntimeRequirement::new("test.runtime", 1)?])?;
        let mut effect_tokens = EffectTokens::default();
        let outputs = lower_custom_call(
            &operation,
            &[input],
            std::slice::from_ref(&column_major_type),
            &[test_matrix_type(2, 3), column_major_type.clone()],
            &mut effect_tokens,
            &mut block,
            &mlir_context,
            location,
        )?;
        let operations = block.operations()?.collect::<Result<Vec<_>, _>>()?;
        assert_eq!(
            operations.iter().map(ToString::to_string).collect::<Vec<_>>(),
            vec![
                "%cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>",
                "%0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<2x3xf32>",
                "%1 = stablehlo.after_all  : !stablehlo.token",
                r#"%2:3 = stablehlo.custom_call @ryft.test.layouts(%0, %1) {api_version = 4 : i32, backend_config = {scale = 2 : i64}, has_side_effect = true, operand_layouts = [dense<[1, 0]> : tensor<2xindex>, dense<> : tensor<0xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>], result_layouts = [dense<[1, 0]> : tensor<2xindex>, dense<[0, 1]> : tensor<2xindex>, dense<> : tensor<0xindex>]} : (tensor<2x3xf32>, !stablehlo.token) -> (tensor<2x3xf32>, tensor<2x3xf32>, !stablehlo.token)"#,
            ],
        );
        assert_eq!(outputs, vec![operations[3].result(0)?.as_ref(), operations[3].result(1)?.as_ref()]);
        assert_eq!(effect_tokens.get(EffectClass::OrderedIo), Some(operations[3].result(2)?.as_ref()));

        // Byte strided layouts and tiles cannot be expressed by StableHLO's custom call layouts, which are
        // permutations, and neither can a permutation that repeats an axis.
        let strided_type = test_matrix_type(2, 3).with_layout(Some(StridedLayout::new(vec![12, 4]).into()));
        let invalid_permutation_type =
            test_matrix_type(2, 3).with_layout(Some(TiledLayout::new(vec![0, 0], Vec::new()).into()));
        let tiled_type = test_matrix_type(2, 3)
            .with_layout(Some(TiledLayout::new(vec![1, 0], vec![Tile::new(vec![TileDimension::Sized(2)])]).into()));
        for (output_type, expected_reason) in [
            (strided_type, "`custom_call` with strided array layout `strided{12,4}`"),
            (
                invalid_permutation_type,
                "`custom_call` with invalid array layout `tiled{0,0}` for rank-2 type `f32[2, 3][layout=tiled{0,0}]`",
            ),
            (tiled_type, "`custom_call` with tiled array layout `tiled{1,0:T(2)}`"),
        ] {
            assert!(matches!(
                lower_custom_call(
                    &CustomCallOperation::new("ryft.test.layouts", vec![output_type.clone()]),
                    &[],
                    &[],
                    &[output_type],
                    &mut EffectTokens::default(),
                    &mut block,
                    &mlir_context,
                    location,
                ),
                Err(Error::Lowering(LoweringError::UnsupportedOperation { operation, reason }))
                    if operation == CUSTOM_CALL_OPERATION_NAME && reason == expected_reason,
            ));
        }
        Ok(())
    }

    #[test]
    fn test_lower_custom_call_peer_counters() -> Result<(), Error> {
        // The counters stay out of the foreign attributes and become a zeroed input that a private output aliases.
        let mlir_context = MlirContext::new();
        let location = mlir_context.unknown_location().as_ref();
        let module = mlir_context.module(location)?;
        let mut block = module.body()?;
        let r#type = test_matrix_type(2, 3);
        let input = r#type.lower_i64_splat(0, &mut block, location)?;
        let operation = CustomCallOperation::new("ryft.test.peers", vec![r#type.clone()])
            .with_attribute("scale", 2i64)
            .with_attribute(PEER_COUNTERS_ATTRIBUTE, 3u32);
        let outputs = lower_custom_call(
            &operation,
            &[input],
            std::slice::from_ref(&r#type),
            std::slice::from_ref(&r#type),
            &mut EffectTokens::default(),
            &mut block,
            &mlir_context,
            location,
        )?;
        let operations = block.operations()?.collect::<Result<Vec<_>, _>>()?;
        assert_eq!(
            operations.iter().map(ToString::to_string).collect::<Vec<_>>(),
            vec![
                "%cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>",
                "%0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<2x3xf32>",
                "%c = stablehlo.constant dense<0> : tensor<ui32>",
                "%1 = stablehlo.broadcast_in_dim %c, dims = [] : (tensor<ui32>) -> tensor<3xui32>",
                r#"%2:2 = stablehlo.custom_call @ryft.test.peers(%0, %1) {api_version = 4 : i32, backend_config = {scale = 2 : i64}, has_side_effect = true, operand_layouts = [dense<[1, 0]> : tensor<2xindex>, dense<0> : tensor<1xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 1, operand_tuple_indices = []>], result_layouts = [dense<[1, 0]> : tensor<2xindex>, dense<0> : tensor<1xindex>]} : (tensor<2x3xf32>, tensor<3xui32>) -> (tensor<2x3xf32>, tensor<3xui32>)"#,
            ],
        );
        assert_eq!(outputs, vec![operations[4].result(0)?.as_ref()]);

        // With no array outputs, the counters are the entire result of the custom call.
        let operation =
            CustomCallOperation::new("ryft.test.peers", vec![]).with_attribute(PEER_COUNTERS_ATTRIBUTE, 3u32);
        let outputs = lower_custom_call(
            &operation,
            &[input],
            std::slice::from_ref(&r#type),
            &[],
            &mut EffectTokens::default(),
            &mut block,
            &mlir_context,
            location,
        )?;
        assert!(outputs.is_empty());
        assert!(module.verify()?);
        let call = block.operations()?.last().unwrap()?;
        assert_eq!(
            call.array_attribute("output_operand_aliases")?,
            mlir_context.array_attribute(&[mlir_context.stable_hlo_output_operand_alias(&[], 1, &[])?]),
        );

        Ok(())
    }

    #[test]
    fn test_lower_custom_call_symmetric_peer_outputs() -> Result<(), Error> {
        let context = MlirContext::new();
        let location = context.unknown_location().as_ref();
        let module = context.module(location)?;
        let mut block = module.body()?;
        let matrix = test_matrix_type(2, 3);
        let input = matrix.lower_i64_splat(0, &mut block, location)?;

        // The handler counts both counter slots. XLA numbers just the results and marks the first and third.
        let operation = CustomCallOperation::new(MOSAIC_GPU_FFI_TARGET, vec![matrix.clone(); 3])
            .with_attribute("symmetric_memory_parameters", "0,0,1,0,1,0");
        for checked in [false, true] {
            let mut call = operation.clone();
            if checked {
                call = call.with_attribute(PEER_COUNTERS_ATTRIBUTE, 3u32);
            }
            let outputs = lower_custom_call(
                &call,
                &[input],
                std::slice::from_ref(&matrix),
                call.output_types(),
                &mut EffectTokens::default(),
                &mut block,
                &context,
                location,
            )?;
            assert_eq!(outputs.len(), 3);
            let lowered = block.operations()?.last().unwrap()?.to_string();
            assert!(lowered.contains(r#"backend_config = {symmetric_memory_parameters = "0,0,1,0,1,0"}"#));
            assert_eq!(
                lowered.contains(r#"mhlo.frontend_attributes = {results_memory_spaces = "{0:7,2:7}"}"#),
                checked,
            );
        }
        Ok(())
    }

    #[test]
    fn test_peer_result_memory_spaces() -> Result<(), Error> {
        let operation = CustomCallOperation::new(MOSAIC_GPU_FFI_TARGET, vec![test_matrix_type(2, 3); 2])
            .with_input_output_alias(0, 1)?;
        let spaces = |flags: &str| peer_result_memory_spaces(&operation, 1, &flags.into());
        assert_eq!(spaces("0,0,1,0,0")?, "{0:7}");
        for flags in ["1,0,1,0,0", "0,1,1,0,0", "0,0,1,1,0", "0,0,1,0,1", "0,0,2,0,0", "0,0,1,0", "0,0,1,0,0,0"] {
            assert!(matches!(spaces(flags), Err(Error::Lowering(LoweringError::UnsupportedOperation { .. }))));
        }
        Ok(())
    }

    #[test]
    fn test_custom_call_token_class() -> Result<(), Error> {
        let operation = CustomCallOperation::new("ryft.test.effect", Vec::new());
        assert_eq!(custom_call_token_class(&operation)?, None);
        assert_eq!(custom_call_token_class(&operation.clone().with_effect_class(EffectClass::UnorderedIo))?, None);
        assert_eq!(
            custom_call_token_class(&operation.clone().with_effect_class(EffectClass::OrderedAssertion))?,
            Some(EffectClass::OrderedAssertion),
        );
        assert_eq!(
            custom_call_token_class(&operation.clone().with_effect_class(EffectClass::OrderedIo))?,
            Some(EffectClass::OrderedIo),
        );
        assert_eq!(
            custom_call_token_class(&operation.clone().with_effect_class(EffectClass::DeviceOrderedIo))?,
            Some(EffectClass::OrderedIo),
        );
        assert!(matches!(
            custom_call_token_class(&operation.with_effect_class(EffectClass::OrderedState)),
            Err(Error::Lowering(LoweringError::UnresolvedState { construct }))
                if construct == "custom_call ryft.test.effect",
        ));
        Ok(())
    }

    #[test]
    fn test_lower_custom_call_attributes() -> Result<(), Error> {
        // Named attributes keep their declaration order, which the dictionary that holds them later sorts.
        let mlir_context = MlirContext::new();
        let location = mlir_context.unknown_location().as_ref();
        let attributes = vec![
            ("scale".to_string(), CustomCallAttribute::from(2.5f32)),
            ("mode".to_string(), CustomCallAttribute::from("fast")),
        ];
        assert_eq!(
            lower_custom_call_attributes(&attributes, &mlir_context, location)?
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>(),
            vec!["scale: 2.500000e+00 : f32", r#"mode: "fast""#],
        );
        assert!(lower_custom_call_attributes(&[], &mlir_context, location)?.is_empty());
        Ok(())
    }

    #[test]
    fn test_lower_custom_call_attribute() -> Result<(), Error> {
        // Each kind lowers to the MLIR attribute that XLA's typed FFI decodes into the matching handler type. Signed
        // and floating-point arrays are dense arrays and unsigned arrays are dense elements, including empty ones.
        // The largest `u64` keeps all of its bits, bytes that are not valid UTF-8 are preserved, and dictionaries
        // recurse.
        let mlir_context = MlirContext::new();
        let location = mlir_context.unknown_location().as_ref();
        for (attribute, expected) in [
            (CustomCallAttribute::from("x"), r#""x""#),
            (CustomCallAttribute::from(vec![0u8, 0x80, 0xff]), r#""\00\80\FF""#),
            (CustomCallAttribute::from(Vec::<u8>::new()), r#""""#),
            (CustomCallAttribute::from(true), "true"),
            (CustomCallAttribute::from(-8i8), "-8 : i8"),
            (CustomCallAttribute::from(-16i16), "-16 : i16"),
            (CustomCallAttribute::from(-32i32), "-32 : i32"),
            (CustomCallAttribute::from(i64::MIN), "-9223372036854775808 : i64"),
            (CustomCallAttribute::from(8u8), "8 : ui8"),
            (CustomCallAttribute::from(16u16), "16 : ui16"),
            (CustomCallAttribute::from(32u32), "32 : ui32"),
            (CustomCallAttribute::from(u64::MAX), "18446744073709551615 : ui64"),
            (CustomCallAttribute::from(2.5f32), "2.500000e+00 : f32"),
            (CustomCallAttribute::from(-0.0f64), "-0.000000e+00 : f64"),
            (CustomCallAttribute::from(vec![1i8, -2]), "array<i8: 1, -2>"),
            (CustomCallAttribute::from(vec![1i16, -2]), "array<i16: 1, -2>"),
            (CustomCallAttribute::from(vec![1i32, -2]), "array<i32: 1, -2>"),
            (CustomCallAttribute::from(vec![1i64, -2]), "array<i64: 1, -2>"),
            (CustomCallAttribute::from(CustomCallArrayAttribute::U8(vec![1, 255])), "dense<[1, 255]> : tensor<2xui8>"),
            (CustomCallAttribute::from(vec![1u16, 2]), "dense<[1, 2]> : tensor<2xui16>"),
            (CustomCallAttribute::from(vec![1u32, 2]), "dense<[1, 2]> : tensor<2xui32>"),
            (CustomCallAttribute::from(vec![1u64, u64::MAX]), "dense<[1, 18446744073709551615]> : tensor<2xui64>"),
            (CustomCallAttribute::from(vec![0.5f32, 1.5]), "array<f32: 5.000000e-01, 1.500000e+00>"),
            (CustomCallAttribute::from(vec![0.25f64]), "array<f64: 2.500000e-01>"),
            (CustomCallAttribute::from(Vec::<i32>::new()), "array<i32>"),
            (CustomCallAttribute::from(CustomCallArrayAttribute::U8(Vec::new())), "dense<> : tensor<0xui8>"),
            (CustomCallAttribute::from(Vec::<u64>::new()), "dense<> : tensor<0xui64>"),
            (CustomCallAttribute::from(Vec::<f64>::new()), "array<f64>"),
            (
                CustomCallAttribute::Dictionary(vec![
                    ("mode".to_string(), CustomCallAttribute::from("fast")),
                    (
                        "nested".to_string(),
                        CustomCallAttribute::Dictionary(vec![("size".to_string(), CustomCallAttribute::from(4i32))]),
                    ),
                ]),
                r#"{mode = "fast", nested = {size = 4 : i32}}"#,
            ),
            (CustomCallAttribute::Dictionary(Vec::new()), "{}"),
        ] {
            assert_eq!(lower_custom_call_attribute(&attribute, &mlir_context, location)?.to_string(), expected);
        }
        Ok(())
    }

    #[test]
    fn test_lower_custom_call_output_memories() -> Result<(), Error> {
        // Results declared in device memory pass through, and every other result is transferred to its memory.
        let mlir_context = MlirContext::new();
        let location = mlir_context.unknown_location().as_ref();
        let module = mlir_context.module(location)?;
        let mut block = module.body()?;
        let output_types = [
            ArrayType::new_static(DataType::F64, [2]),
            ArrayType::new_static(DataType::F64, [2]).with_memory(Memory::Host { pinned: true }),
            ArrayType::new_static(DataType::F64, [2]).with_memory(Memory::Host { pinned: false }),
        ];
        let results = output_types
            .iter()
            .map(|output_type| output_type.lower_i64_splat(0, &mut block, location))
            .collect::<Result<Vec<_>, _>>()?;
        let placed =
            lower_custom_call_output_memories(results.clone(), &output_types, &mut block, &mlir_context, location)?;
        assert_eq!(placed.len(), 3);
        assert_eq!(placed[0], results[0]);
        assert_eq!(
            block.operations()?.map(|operation| Ok(operation?.to_string())).collect::<Result<Vec<_>, Error>>()?,
            vec![
                "%cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>",
                "%0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f64>) -> tensor<2xf64>",
                "%cst_0 = stablehlo.constant dense<0.000000e+00> : tensor<f64>",
                "%1 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f64>) -> tensor<2xf64>",
                "%cst_1 = stablehlo.constant dense<0.000000e+00> : tensor<f64>",
                "%2 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f64>) -> tensor<2xf64>",
                r#"%3 = stablehlo.custom_call @annotate_device_placement(%1) {backend_config = "", has_side_effect = true, mhlo.frontend_attributes = {_xla_buffer_placement = "pinned_host"}} : (tensor<2xf64>) -> tensor<2xf64>"#,
                r#"%4 = stablehlo.custom_call @annotate_device_placement(%2) {backend_config = "", has_side_effect = true, mhlo.frontend_attributes = {_xla_buffer_placement = "unpinned_host"}} : (tensor<2xf64>) -> tensor<2xf64>"#,
            ],
        );
        Ok(())
    }
}
