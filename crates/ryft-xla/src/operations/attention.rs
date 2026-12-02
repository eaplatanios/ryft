//! cuDNN fused attention implementations of the named attention definitions. The named attention definitions, which
//! [`AttentionKey`] identifies, carry their portable bodies, which every backend can lower. On CUDA targets, this
//! module replaces eligible calls with cuDNN's fused multi-head attention custom calls, which
//! [`FusedAttention::for_call`] selects from the decoded key and the boundary of each call. This module owns only
//! the fused kernels' eligibility, physical bound materialization, ABI configuration, and output refinement. The
//! attention mathematics (e.g., grouped head expansion, masking, and softmax) remain exclusively in the core bodies.

use std::sync::Arc;

use ryft_core::macros::check_count;
use ryft_core::{
    ArrayType, AttentionConfiguration, AttentionImplementation, AttentionInputs, AttentionKey, CompositeKey,
    DOT_PRODUCT_ATTENTION_BACKWARD_COMPOSITE_NAME, DOT_PRODUCT_ATTENTION_COMPOSITE_NAME, DataType, Dimension,
    Parameterized, Placeholder, ProgramError, ReductionKind, Shape,
};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::dialects::stable_hlo::{CustomCallApiVersion, CustomCallMemoryLayouts};
use ryft_mlir::{
    Attribute, Block, BlockRef, Context as MlirContext, LocationRef, Operation as MlirOperation, Value as MlirValue,
    ValueRef,
};

use crate::lowering::rules::LoweringRules;
use crate::operations::extrema::FloatExtremumForm;
use crate::operations::reductions::ReductionKindLoweringExtension;
use crate::{
    ArrayTypeExtension, ArrayTypeLoweringExtension, CompositeReplacement, Error, LoweringError, LoweringRule,
    LoweringRuleContext, PhysicalStoragePadding, Type,
};

/// Returns `rules` with the built-in rules of the named attention definitions added to it.
#[inline]
pub(crate) fn register_lowering_rules(rules: LoweringRules) -> LoweringRules {
    let rule: Arc<dyn LoweringRule> = Arc::new(FusedAttentionLoweringRule);
    rules
        .with_builtin_named_composite_rule(DOT_PRODUCT_ATTENTION_COMPOSITE_NAME, Arc::clone(&rule))
        .with_builtin_named_composite_rule(DOT_PRODUCT_ATTENTION_BACKWARD_COMPOSITE_NAME, rule)
}

/// cuDNN fused attention implementation of one call of a named attention definition, which
/// [`FusedAttention::for_call`] selects.
enum FusedAttention {
    /// Fused forward kernels for a call of the forward attention definition.
    Forward {
        /// Configuration of the definition.
        configuration: AttentionConfiguration,

        /// Structure of the inputs of the definition (i.e., which optional inputs are present).
        input_structure: AttentionInputs<Placeholder>,

        /// Whether the definition also returns the log-sum-exp residual of its softmax.
        return_residual: bool,
    },

    /// Fused backward kernels for a call of the backward attention definition.
    Backward {
        /// Configuration of the definition.
        configuration: AttentionConfiguration,

        /// Structure of the inputs of the definition (i.e., which optional inputs are present).
        input_structure: AttentionInputs<Placeholder>,
    },
}

impl FusedAttention {
    /// Returns the [`FusedAttention`] instance that replaces the calls of the named attention definition `key` with
    /// the provided input and output types when lowering for `target_platform`, or [`None`] when the calls lower their
    /// portable body. Keys that do not name an attention definition, malformed attention keys, and boundaries whose
    /// types are not array types are declined. [`AttentionImplementation::Portable`] always lowers the body, and so
    /// does a call with a dropout state, because the fused kernels cannot reproduce the mask of a random state that
    /// the caller provides. [`AttentionImplementation::Automatic`] selects the fused kernels when
    /// [`fused_attention_eligibility`] accepts the boundary and its head dimension is within
    /// [`fused_attention_portable_head_dimension_limit`], and the body otherwise. [`AttentionImplementation::Fused`]
    /// selects the fused kernels when they are eligible and returns an error that reports why they are not otherwise,
    /// so that it never silently changes the requested numerics.
    ///
    /// # Errors
    ///
    /// Returns [`LoweringError::UnsupportedOperation`] when the call requests the fused kernels, and they cannot
    /// implement it.
    fn for_call(
        key: &CompositeKey,
        input_types: &[Type],
        output_types: &[Type],
        target_platform: Option<&str>,
    ) -> Result<Option<Self>, Error> {
        let Ok(Some(key)) = AttentionKey::from_composite_key(key) else {
            return Ok(None);
        };

        let configuration = key.configuration();
        let input_structure = key.input_structure();
        let implementation = configuration.implementation();
        if implementation == AttentionImplementation::Portable {
            return Ok(None);
        }

        let Some(input_types) = input_types
            .iter()
            .map(|r#type| <&ArrayType>::try_from(r#type).ok().cloned())
            .collect::<Option<Vec<_>>>()
        else {
            return Ok(None);
        };

        if output_types
            .iter()
            .map(|r#type| <&ArrayType>::try_from(r#type).ok().cloned())
            .collect::<Option<Vec<_>>>()
            .is_none()
        {
            return Ok(None);
        }

        let name = match key {
            AttentionKey::Forward { .. } => DOT_PRODUCT_ATTENTION_COMPOSITE_NAME,
            AttentionKey::Backward { .. } => DOT_PRODUCT_ATTENTION_BACKWARD_COMPOSITE_NAME,
        };

        let unavailable = |reason: String| match implementation {
            AttentionImplementation::Fused => Err(Error::Lowering(LoweringError::UnsupportedOperation {
                operation: name.to_string(),
                reason: format!("the fused attention implementation is unavailable because {reason}"),
            })),
            AttentionImplementation::Automatic | AttentionImplementation::Portable => Ok(None),
        };

        if input_structure.dropout_state.is_some() {
            return unavailable(
                "the fused kernels cannot reproduce the dropout mask of a dropout state; \
                 omit the dropout state to use the fused kernels' own mask"
                    .to_string(),
            );
        }

        let expected_input_count =
            input_structure.parameter_count() + 3 * usize::from(matches!(key, AttentionKey::Backward { .. }));
        if input_types.len() != expected_input_count {
            return Ok(None);
        }

        match fused_attention_eligibility(configuration, input_structure, input_types.as_slice(), target_platform) {
            // The largest head dimension that cuDNN supports depends on the GPU architecture, which lowering does not
            // know, so the automatic implementation only selects the fused kernels within the limit that holds for
            // every architecture. A request for the fused kernels is passed on, and cuDNN reports a head dimension
            // that the GPU does not support.
            Ok(FmhaEligibility::Eligible)
                if implementation == AttentionImplementation::Automatic
                    && attention_dimensions(&input_types[0])
                        .ok()
                        .and_then(|[_, _, _, head]| head.value())
                        .is_none_or(|head_dimension| {
                            let training = !matches!(key, AttentionKey::Forward { return_residual: false, .. });
                            head_dimension > fused_attention_portable_head_dimension_limit(training)
                        }) =>
            {
                Ok(None)
            }
            Ok(FmhaEligibility::Eligible) => Ok(Some(match key {
                AttentionKey::Forward { return_residual, .. } => {
                    Self::Forward { configuration, input_structure, return_residual }
                }
                AttentionKey::Backward { .. } => Self::Backward { configuration, input_structure },
            })),
            Ok(FmhaEligibility::Ineligible(reason)) => unavailable(reason.to_string()),
            Err(error) => unavailable(error.to_string()),
        }
    }

    /// Returns the configuration of the attention definition that this implementation uses.
    fn configuration(&self) -> AttentionConfiguration {
        match self {
            Self::Forward { configuration, .. } | Self::Backward { configuration, .. } => *configuration,
        }
    }

    // TODO(eaplatanios): Review from here onwards.

    /// Lowers one call with this implementation, whose boundary has the provided input and output types, to operations
    /// appended to `block`, returning one MLIR value per output.
    fn lower<'b, 'c: 'b, 't: 'c>(
        &self,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[Type],
        output_types: &[Type],
        block: &mut BlockRef<'b, 'c, 't>,
        location: LocationRef<'c, 't>,
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let mlir_context = block.context();
        let array_types = |types: &[Type]| {
            types
                .iter()
                .map(|r#type| <&ArrayType>::try_from(r#type).cloned())
                .collect::<Result<Vec<_>, _>>()
                .map_err(ProgramError::from)
        };
        match self {
            Self::Forward { configuration, input_structure, return_residual } => {
                let configuration = *configuration;
                let input_structure = *input_structure;
                let return_residual = *return_residual;
                let input_types = &array_types(input_types)?;
                let output_types = &array_types(output_types)?;

                // Emit the fused forward call with BNTH inputs and restore output rank and dynamic dimensions.
                let input_count = input_structure.parameter_count();
                if input_values.len() != input_count || input_values.len() != input_types.len() {
                    return Err(
                        ProgramError::InvalidInputCount { expected: input_count, actual: input_values.len() }.into()
                    );
                }

                let expected_output_count = if return_residual { 2 } else { 1 };
                check_count!("output", output_types, expected_output_count, ProgramError);

                let indices = attention_input_indices(input_structure);
                let uses_sequence_lengths = input_structure.query_sequence_lengths.is_some()
                    || input_structure.key_value_sequence_lengths.is_some();
                let data_type = input_types[0].data_type();
                let [batch, query_sequence, heads, head_dimension] = attention_dimensions(&input_types[0])?;
                let [_, key_value_sequence, _, _] = attention_dimensions(&input_types[1])?;

                let heads = heads.value().ok_or_else(|| {
                    Error::Lowering(LoweringError::UnsupportedOperation {
                        operation: DOT_PRODUCT_ATTENTION_COMPOSITE_NAME.to_string(),
                        reason: "the heads dimension must be static".to_string(),
                    })
                })?;

                let head_dimension = head_dimension.value().ok_or_else(|| {
                    Error::Lowering(LoweringError::UnsupportedOperation {
                        operation: DOT_PRODUCT_ATTENTION_COMPOSITE_NAME.to_string(),
                        reason: "the head dimension must be static".to_string(),
                    })
                })?;

                let physical_batch = attention_physical_extent(&batch)?;
                let physical_query_sequence = attention_physical_extent(&query_sequence)?;
                let physical_key_value_sequence = attention_physical_extent(&key_value_sequence)?;
                // TODO(eaplatanios): I don't like nested scopes / blocks. Remove it.
                {
                    let mut physical_inputs = input_values
                        .iter()
                        .zip(input_types)
                        .map(|(value, r#type)| {
                            r#type.lower_padded_physical_storage(
                                *value,
                                PhysicalStoragePadding::Constant(0.0),
                                block,
                                mlir_context,
                                location,
                            )
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    for index in 0..3 {
                        let physical_type = input_types[index].physical_bound_type()?;
                        physical_inputs[index] =
                            normalize_fused_attention_operand(physical_inputs[index], &physical_type, block, location)?;
                    }
                    let score_type = attention_array_type(
                        data_type,
                        &[physical_batch, heads, physical_query_sequence, physical_key_value_sequence],
                    );
                    let bias = prepare_fused_attention_bias(
                        &indices,
                        physical_inputs.as_slice(),
                        input_types,
                        &score_type,
                        block,
                        mlir_context,
                        location,
                    )?;
                    let sequence_lengths = if uses_sequence_lengths {
                        let query_lengths = match indices.query_sequence_lengths {
                            Some(index) => physical_inputs[index],
                            None => synthesize_fused_attention_sequence_lengths(
                                input_values[0],
                                input_types[0].rank() - 3,
                                &batch,
                                physical_batch,
                                block,
                                mlir_context,
                                location,
                            )?,
                        };
                        let key_value_lengths = match indices.key_value_sequence_lengths {
                            Some(index) => physical_inputs[index],
                            None => synthesize_fused_attention_sequence_lengths(
                                input_values[1],
                                input_types[1].rank() - 3,
                                &batch,
                                physical_batch,
                                block,
                                mlir_context,
                                location,
                            )?,
                        };
                        Some((query_lengths, key_value_lengths))
                    } else {
                        None
                    };
                    let element_type = if data_type == DataType::BF16 { "BF16" } else { "F16" };
                    let backend_config = fused_attention_backend_config(
                        element_type,
                        [physical_batch, heads, physical_query_sequence, physical_key_value_sequence],
                        configuration.scale_for(head_dimension),
                        fused_attention_mask_type(fused_attention_is_causal(configuration), sequence_lengths.is_some()),
                        // In BTNH layout, Q·Kᵀ contracts the head axis and P·V contracts the key/value sequence axis.
                        "\"bmm1_dot_dimension_numbers\":\
                         {\"lhs_contracting_dimensions\":[\"3\"],\"rhs_contracting_dimensions\":[\"3\"],\
                         \"lhs_batch_dimensions\":[\"0\",\"2\"],\"rhs_batch_dimensions\":[\"0\",\"2\"]},\
                         \"bmm2_dot_dimension_numbers\":{\"lhs_contracting_dimensions\":[\"3\"],\
                         \"rhs_contracting_dimensions\":[\"1\"],\"lhs_batch_dimensions\":[\"0\",\"1\"],\
                         \"rhs_batch_dimensions\":[\"0\",\"2\"]}",
                        configuration,
                    );
                    // The operand order matches the input order of the boundary exactly, so the bias sits after the value and
                    // the `i32[batch]` sequence lengths trail. The workspace result is declared at size zero, because the
                    // compiler resizes it as needed, and the training form inserts the `f32[b, n, t]` log-sum-exp residual
                    // before it.
                    let mut operands = physical_inputs[..3].to_vec();
                    if let Some(bias) = bias {
                        operands.push(bias);
                    }
                    if let Some((query_lengths, key_value_lengths)) = sequence_lengths {
                        operands.extend([query_lengths, key_value_lengths]);
                    }
                    let mut operand_layouts = vec![vec![3, 2, 1, 0]; if bias.is_some() { 4 } else { 3 }];
                    if sequence_lengths.is_some() {
                        operand_layouts.extend([vec![0], vec![0]]);
                    }
                    let attended_type = attention_array_type(
                        data_type,
                        &[physical_batch, heads, physical_query_sequence, head_dimension],
                    );
                    let mut custom_call_output_types = vec![attended_type.lower(mlir_context, location)?];
                    let mut result_layouts = vec![vec![3, 1, 2, 0]];
                    if return_residual {
                        let residual_type =
                            attention_array_type(DataType::F32, &[physical_batch, heads, physical_query_sequence]);
                        custom_call_output_types.push(residual_type.lower(mlir_context, location)?);
                        result_layouts.push(vec![2, 1, 0]);
                    }
                    custom_call_output_types
                        .push(attention_array_type(DataType::U8, &[0]).lower(mlir_context, location)?);
                    result_layouts.push(vec![0]);
                    let custom_call = block.append_operation(stable_hlo::custom_call(
                        operands.as_slice(),
                        fused_attention_target_name(bias.is_some(), configuration.dropout().is_some(), false).as_str(),
                        false,
                        Some(mlir_context.string_attribute(backend_config.as_str()).as_ref()),
                        CustomCallApiVersion::StatusReturning,
                        &[],
                        Some(CustomCallMemoryLayouts { operands: operand_layouts, results: result_layouts }),
                        &[],
                        None,
                        &custom_call_output_types,
                        location,
                    )?)?;
                    let attended = custom_call.result(0).unwrap().as_ref();
                    let result = block.append_operation(stable_hlo::transpose(attended, &[0, 2, 1, 3], location)?)?;
                    let mut result = result.result(0).unwrap().as_ref();
                    if input_types[0].rank() == 3 {
                        let reshaped = block.append_operation(stable_hlo::reshape(
                            result,
                            &[physical_query_sequence, heads, head_dimension],
                            location,
                        )?)?;
                        result = reshaped.result(0).unwrap().as_ref();
                    }
                    let output_sources =
                        (0..input_types[0].rank()).map(|axis| (input_values[0], axis)).collect::<Vec<_>>();
                    let result = output_types[0].restore_dynamic_dimensions(
                        result,
                        output_sources.as_slice(),
                        block,
                        mlir_context,
                        location,
                    )?;
                    let mut results = vec![result];
                    if return_residual {
                        let residual = custom_call.result(1).unwrap().as_ref();
                        // The kernels return the residual in `f32`, which is the data type of the residual of the definition
                        // for every query data type, so it only moves from the `BNT` form of the kernels to the `BTN` form. It
                        // is never rounded to the query data type, because the backward kernels consume it exactly as returned.
                        let residual =
                            block.append_operation(stable_hlo::transpose(residual, &[0, 2, 1], location)?)?;
                        let mut residual = residual.result(0).unwrap().as_ref();
                        if input_types[0].rank() == 3 {
                            let reshaped = block.append_operation(stable_hlo::reshape(
                                residual,
                                &[physical_query_sequence, heads],
                                location,
                            )?)?;
                            residual = reshaped.result(0).unwrap().as_ref();
                        }
                        let residual_sources =
                            (0..output_types[1].rank()).map(|axis| (input_values[0], axis)).collect::<Vec<_>>();
                        results.push(output_types[1].restore_dynamic_dimensions(
                            residual,
                            residual_sources.as_slice(),
                            block,
                            mlir_context,
                            location,
                        )?);
                    }
                    Ok(results)
                }
            }
            Self::Backward { configuration, input_structure } => {
                let configuration = *configuration;
                let input_structure = *input_structure;
                let input_types = &array_types(input_types)?;
                let output_types = &array_types(output_types)?;

                // Assemble cuDNN's backward ABI and restore each cotangent's type and dynamic dimensions.
                let input_count = input_structure.parameter_count() + 3;
                if input_values.len() != input_count || input_values.len() != input_types.len() {
                    return Err(
                        ProgramError::InvalidInputCount { expected: input_count, actual: input_values.len() }.into()
                    );
                }

                let indices = attention_input_indices(input_structure);
                let uses_sequence_lengths = input_structure.query_sequence_lengths.is_some()
                    || input_structure.key_value_sequence_lengths.is_some();

                if output_types.len() < 3 || output_types.len() > 3 + usize::from(input_structure.bias.is_some()) {
                    return Err(ProgramError::InvalidOutputCount {
                        expected: 3 + usize::from(input_structure.bias.is_some()),
                        actual: output_types.len(),
                    }
                    .into());
                }

                let data_type = input_types[0].data_type();
                let [batch, query_sequence, heads, head_dimension] = attention_dimensions(&input_types[0])?;
                let [_, key_value_sequence, key_value_heads, _] = attention_dimensions(&input_types[1])?;

                let heads = heads.value().ok_or_else(|| {
                    Error::Lowering(LoweringError::UnsupportedOperation {
                        operation: DOT_PRODUCT_ATTENTION_BACKWARD_COMPOSITE_NAME.to_string(),
                        reason: "the heads dimension must be static".to_string(),
                    })
                })?;

                let key_value_heads = key_value_heads.value().ok_or_else(|| {
                    Error::Lowering(LoweringError::UnsupportedOperation {
                        operation: DOT_PRODUCT_ATTENTION_BACKWARD_COMPOSITE_NAME.to_string(),
                        reason: "the key/value heads dimension must be static".to_string(),
                    })
                })?;

                let head_dimension = head_dimension.value().ok_or_else(|| {
                    Error::Lowering(LoweringError::UnsupportedOperation {
                        operation: DOT_PRODUCT_ATTENTION_BACKWARD_COMPOSITE_NAME.to_string(),
                        reason: "the head dimension must be static".to_string(),
                    })
                })?;

                let physical_batch = attention_physical_extent(&batch)?;
                let physical_query_sequence = attention_physical_extent(&query_sequence)?;
                let physical_key_value_sequence = attention_physical_extent(&key_value_sequence)?;
                let offset = input_structure.parameter_count();
                // TODO(eaplatanios): I don't like nested scopes / blocks. Remove it.
                {
                    let mut physical_inputs = input_values
                        .iter()
                        .zip(input_types)
                        .map(|(value, r#type)| {
                            r#type.lower_padded_physical_storage(
                                *value,
                                PhysicalStoragePadding::Constant(0.0),
                                block,
                                mlir_context,
                                location,
                            )
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    for index in [0, 1, 2, offset, offset + 2] {
                        let physical_type = input_types[index].physical_bound_type()?;
                        physical_inputs[index] =
                            normalize_fused_attention_operand(physical_inputs[index], &physical_type, block, location)?;
                    }
                    let score_dimensions =
                        [physical_batch, heads, physical_query_sequence, physical_key_value_sequence];
                    let score_type = attention_array_type(data_type, &score_dimensions);
                    let bias = prepare_fused_attention_bias(
                        &indices,
                        physical_inputs.as_slice(),
                        input_types,
                        &score_type,
                        block,
                        mlir_context,
                        location,
                    )?;
                    let sequence_lengths = if uses_sequence_lengths {
                        let query_lengths = match indices.query_sequence_lengths {
                            Some(index) => physical_inputs[index],
                            None => synthesize_fused_attention_sequence_lengths(
                                input_values[0],
                                input_types[0].rank() - 3,
                                &batch,
                                physical_batch,
                                block,
                                mlir_context,
                                location,
                            )?,
                        };
                        let key_value_lengths = match indices.key_value_sequence_lengths {
                            Some(index) => physical_inputs[index],
                            None => synthesize_fused_attention_sequence_lengths(
                                input_values[1],
                                input_types[1].rank() - 3,
                                &batch,
                                physical_batch,
                                block,
                                mlir_context,
                                location,
                            )?,
                        };
                        Some((query_lengths, key_value_lengths))
                    } else {
                        None
                    };
                    let element_type = if data_type == DataType::BF16 { "BF16" } else { "F16" };
                    let backend_config = fused_attention_backend_config(
                        element_type,
                        score_dimensions,
                        configuration.scale_for(head_dimension),
                        fused_attention_mask_type(fused_attention_is_causal(configuration), sequence_lengths.is_some()),
                        // The backward ABI records the dot dimensions for dS·K, dSᵀ·Q, dO·Vᵀ, and Pᵀ·dO.
                        "\"bmm1_grad_gemm1_dot_dimension_numbers\":\
                         {\"lhs_contracting_dimensions\":[\"2\"],\"rhs_contracting_dimensions\":[\"1\"],\
                         \"lhs_batch_dimensions\":[\"0\",\"1\"],\"rhs_batch_dimensions\":[\"0\",\"2\"]},\
                         \"bmm1_grad_gemm2_dot_dimension_numbers\":{\"lhs_contracting_dimensions\":[\"3\"],\
                         \"rhs_contracting_dimensions\":[\"1\"],\"lhs_batch_dimensions\":[\"0\",\"1\"],\
                         \"rhs_batch_dimensions\":[\"0\",\"2\"]},\
                         \"bmm2_grad_gemm1_dot_dimension_numbers\":{\"lhs_contracting_dimensions\":[\"2\"],\
                         \"rhs_contracting_dimensions\":[\"1\"],\"lhs_batch_dimensions\":[\"0\",\"1\"],\
                         \"rhs_batch_dimensions\":[\"0\",\"2\"]},\
                         \"bmm2_grad_gemm2_dot_dimension_numbers\":{\"lhs_contracting_dimensions\":[\"3\"],\
                         \"rhs_contracting_dimensions\":[\"3\"],\"lhs_batch_dimensions\":[\"0\",\"2\"],\
                         \"rhs_batch_dimensions\":[\"0\",\"2\"]}",
                        configuration,
                    );
                    let residual_input = if input_types[0].rank() == 3 {
                        let reshaped = block.append_operation(stable_hlo::reshape(
                            physical_inputs[offset + 1],
                            &[1, physical_query_sequence, heads],
                            location,
                        )?)?;
                        reshaped.result(0).unwrap().as_ref()
                    } else {
                        physical_inputs[offset + 1]
                    };
                    // The residual of the definition has the `f32` data type that the kernels consume, so it only returns from
                    // the `BTN` form to the `BNT` form of the kernels.
                    let residual =
                        block.append_operation(stable_hlo::transpose(residual_input, &[0, 2, 1], location)?)?;
                    let residual = residual.result(0).unwrap().as_ref();
                    // The kernel call order `(Q, K, V, residual, dO[, bias], O[, q_seqlen, kv_seqlen])` differs from the
                    // input order of the boundary, and places the bias between the output cotangent and the forward output.
                    let mut operands = vec![
                        physical_inputs[0],
                        physical_inputs[1],
                        physical_inputs[2],
                        residual,
                        physical_inputs[offset + 2],
                    ];
                    let mut operand_layouts =
                        vec![vec![3, 2, 1, 0], vec![3, 2, 1, 0], vec![3, 2, 1, 0], vec![2, 1, 0], vec![3, 2, 1, 0]];
                    if let Some(bias) = bias {
                        operands.push(bias);
                        operand_layouts.push(vec![3, 2, 1, 0]);
                    }
                    operands.push(physical_inputs[offset]);
                    operand_layouts.push(vec![3, 2, 1, 0]);
                    if let Some((query_lengths, key_value_lengths)) = sequence_lengths {
                        operands.extend([query_lengths, key_value_lengths]);
                        operand_layouts.extend([vec![0], vec![0]]);
                    }
                    let query_gradient_type = attention_array_type(
                        data_type,
                        &[physical_batch, heads, physical_query_sequence, head_dimension],
                    );
                    let key_value_gradient_type = attention_array_type(
                        data_type,
                        &[physical_batch, key_value_heads, physical_key_value_sequence, head_dimension],
                    );
                    let mut custom_call_output_types = vec![
                        query_gradient_type.lower(mlir_context, location)?,
                        key_value_gradient_type.lower(mlir_context, location)?,
                        key_value_gradient_type.lower(mlir_context, location)?,
                    ];
                    let mut result_layouts = vec![vec![3, 1, 2, 0], vec![3, 1, 2, 0], vec![3, 1, 2, 0]];
                    if bias.is_some() {
                        custom_call_output_types.push(score_type.lower(mlir_context, location)?);
                        result_layouts.push(vec![3, 2, 1, 0]);
                    }
                    custom_call_output_types
                        .push(attention_array_type(DataType::U8, &[0]).lower(mlir_context, location)?);
                    result_layouts.push(vec![0]);
                    let custom_call = block.append_operation(stable_hlo::custom_call(
                        operands.as_slice(),
                        fused_attention_target_name(bias.is_some(), configuration.dropout().is_some(), true).as_str(),
                        false,
                        Some(mlir_context.string_attribute(backend_config.as_str()).as_ref()),
                        CustomCallApiVersion::StatusReturning,
                        &[],
                        Some(CustomCallMemoryLayouts { operands: operand_layouts, results: result_layouts }),
                        &[],
                        None,
                        &custom_call_output_types,
                        location,
                    )?)?;
                    // Each gradient comes back in the physical `[b, n, seq, h]` layout and transposes to the logical
                    // `BTNH`/`BSNH` layout, which is a pure bitcast given the declared result layouts. The bias cotangent keeps
                    // its own shape.
                    let mut results = Vec::with_capacity(output_types.len());
                    for index in 0..3 {
                        let gradient = custom_call.result(index).unwrap();
                        let transposed = block.append_operation(stable_hlo::transpose(
                            gradient.as_ref(),
                            &[0, 2, 1, 3],
                            location,
                        )?)?;
                        let transposed = transposed.result(0).unwrap().as_ref();
                        let mut transposed = transposed;
                        if input_types[index].rank() == 3 {
                            let dimensions = output_types[index].physical_bound_type()?.static_dimensions().unwrap();
                            let reshaped = block.append_operation(stable_hlo::reshape(
                                transposed,
                                dimensions.as_slice(),
                                location,
                            )?)?;
                            transposed = reshaped.result(0).unwrap().as_ref();
                        }
                        let sources =
                            (0..input_types[index].rank()).map(|axis| (input_values[index], axis)).collect::<Vec<_>>();
                        results.push(output_types[index].restore_dynamic_dimensions(
                            transposed,
                            sources.as_slice(),
                            block,
                            mlir_context,
                            location,
                        )?);
                    }
                    if let Some(bias_index) = indices.bias
                        && output_types.len() == 4
                    {
                        let bias_type = &input_types[bias_index];
                        let physical_bias_type = bias_type.physical_bound_type()?;
                        let mut normalized_bias_dimensions = physical_bias_type.static_dimensions().unwrap();
                        normalized_bias_dimensions.splice(0..0, std::iter::repeat_n(1, 4 - bias_type.rank()));
                        let reduced_axes = normalized_bias_dimensions
                            .iter()
                            .zip(&score_dimensions)
                            .enumerate()
                            .filter_map(|(axis, (bias, score))| (*bias == 1 && score != bias).then_some(axis))
                            .collect::<Vec<_>>();
                        let mut bias_cotangent = custom_call.result(3).unwrap().as_ref();
                        if !reduced_axes.is_empty() {
                            let reduced_dimensions = score_dimensions
                                .iter()
                                .enumerate()
                                .filter_map(|(axis, dimension)| (!reduced_axes.contains(&axis)).then_some(*dimension))
                                .collect::<Vec<_>>();
                            let reduced_type = attention_array_type(data_type, reduced_dimensions.as_slice());
                            bias_cotangent = ReductionKind::Sum.lower(
                                reduced_axes.as_slice(),
                                bias_cotangent,
                                &reduced_type,
                                FloatExtremumForm::TotalOrder,
                                block,
                                mlir_context,
                                location,
                            )?;
                        }
                        // The reduced cotangent returns to the shape of the bias before it is converted to the data type of the
                        // bias, because a conversion keeps the shape of its input.
                        bias_cotangent = block
                            .append_operation(stable_hlo::reshape(
                                bias_cotangent,
                                physical_bias_type.static_dimensions().unwrap().as_slice(),
                                location,
                            )?)?
                            .result(0)
                            .unwrap()
                            .as_ref();
                        if bias_type.data_type() != data_type {
                            let converted = block.append_operation(stable_hlo::convert(
                                bias_cotangent,
                                physical_bias_type.lower(mlir_context, location)?,
                                location,
                            )?)?;
                            bias_cotangent = converted.result(0).unwrap().as_ref();
                        }
                        let sources =
                            (0..bias_type.rank()).map(|axis| (input_values[bias_index], axis)).collect::<Vec<_>>();
                        results.push(output_types.last().unwrap().restore_dynamic_dimensions(
                            bias_cotangent,
                            sources.as_slice(),
                            block,
                            mlir_context,
                            location,
                        )?);
                    }
                    Ok(results)
                }
            }
        }
    }
}

/// [`LoweringRule`] that replaces the calls of the named attention definitions with the cuDNN fused attention
/// kernels that [`FusedAttention::for_call`] selects for them.
struct FusedAttentionLoweringRule;

impl LoweringRule for FusedAttentionLoweringRule {
    fn lower<'b, 'c: 'b, 't: 'c>(
        &self,
        context: &mut dyn LoweringRuleContext<'b, 'c, 't>,
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let implementation = match context.composite_key() {
            Some(key) => {
                FusedAttention::for_call(key, context.input_types(), context.output_types(), context.target_platform())?
            }
            None => None,
        };
        match implementation {
            Some(implementation) => {
                let (input_values, location) = (context.input_values().to_vec(), context.location());
                let (input_types, output_types) = (context.input_types().to_vec(), context.output_types().to_vec());
                implementation.lower(&input_values, &input_types, &output_types, &mut context.block(), location)
            }
            None => context.lower_default(),
        }
    }

    fn replacement(
        &self,
        key: &CompositeKey,
        input_types: &[Type],
        output_types: &[Type],
        target_platform: Option<&str>,
    ) -> Result<CompositeReplacement, Error> {
        // A call that explicitly requests the fused kernels must never silently run its portable body instead.
        let implementation = FusedAttention::for_call(key, input_types, output_types, target_platform)?;
        Ok(match implementation.map(|implementation| implementation.configuration().implementation()) {
            None => CompositeReplacement::None,
            Some(AttentionImplementation::Fused) => CompositeReplacement::Required,
            Some(AttentionImplementation::Automatic | AttentionImplementation::Portable) => {
                CompositeReplacement::Optional
            }
        })
    }
}

/// Result of checking one attention boundary against the complete cuDNN fMHA contract.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum FmhaEligibility {
    /// The boundary can use the fused custom call without changing its semantics.
    Eligible,

    /// The boundary must use the portable decomposition, with the reason that the diagnostics of explicit requests for
    /// the fused kernels report.
    Ineligible(&'static str),
}

/// Canonical `[batch, sequence, heads, head_dimension]` dimensions of one rank-3 or rank-4 attention type.
fn attention_dimensions(input_type: &ArrayType) -> Result<[Dimension; 4], Error> {
    match input_type.shape().dimensions() {
        [sequence, heads, head_dimension] => {
            Ok([Dimension::Static(1), sequence.clone(), heads.clone(), head_dimension.clone()])
        }
        [batch, sequence, heads, head_dimension] => {
            Ok([batch.clone(), sequence.clone(), heads.clone(), head_dimension.clone()])
        }
        _ => Err(Error::Lowering(LoweringError::UnsupportedOperation {
            operation: DOT_PRODUCT_ATTENTION_COMPOSITE_NAME.to_string(),
            reason: format!(
                "`{DOT_PRODUCT_ATTENTION_COMPOSITE_NAME}` operand must have rank 3 or 4 but got rank {}",
                input_type.rank(),
            ),
        })),
    }
}

/// Returns the physical maximum extent of one attention dimension.
fn attention_physical_extent(dimension: &Dimension) -> Result<usize, Error> {
    match dimension {
        Dimension::Static(extent) => Ok(*extent),
        Dimension::Dynamic(variable) => {
            variable.bounds().upper().and_then(|upper| upper.checked_sub(1)).ok_or_else(|| {
                Error::Lowering(LoweringError::UnsupportedOperation {
                    operation: DOT_PRODUCT_ATTENTION_COMPOSITE_NAME.to_string(),
                    reason: format!(
                        "`{DOT_PRODUCT_ATTENTION_COMPOSITE_NAME}` dimension {variable} needs a finite positive \
                         physical bound",
                    ),
                })
            })
        }
    }
}

/// Returns an [`ArrayType`] with the provided data type and dimensions used by the attention lowerings.
fn attention_array_type<D: Clone + Into<Dimension>>(data_type: DataType, dimensions: &[D]) -> ArrayType {
    ArrayType::new(data_type, Shape::new(dimensions.iter().cloned().map(Into::into).collect()))
}

/// Renders the `GpuBackendConfig` proto JSON string of one cuDNN fMHA custom call, which is the raw backend
/// configuration form that XLA's cuDNN custom call compiler parses rather than a typed FFI dictionary. The string
/// carries the score scale, the intermediate `[batch, q_heads, q_seq, kv_seq]` score shape at the operand element
/// type, the mask kind, the forward or backward dot dimension numbers, the dropout rate and seed, and the sliding
/// window length. The backward path derives the `P` descriptor and residual strides from the score shape.
fn fused_attention_backend_config(
    element_type: &str,
    intermediate_dimensions: [usize; 4],
    scale: f64,
    mask_type: &str,
    dot_dimension_numbers: &str,
    configuration: AttentionConfiguration,
) -> String {
    let [batch, heads, query_sequence, key_value_sequence] = intermediate_dimensions;
    // The `{:?}` rate formatting keeps the validated `0.0` spelling for the off state while rendering set rates
    // with their shortest round trip form.
    let dropout_rate = configuration.dropout().unwrap_or(0.0);
    // Both directions use the same seed to reproduce the dropout mask. Keep 42 as the default and encode the signed
    // 64-bit seed as a JSON string so large values survive proto JSON parsing exactly.
    let seed = configuration.dropout_seed().unwrap_or(42);
    let sliding_window_length = fused_attention_sliding_window_length(configuration);
    format!(
        "{{\"operation_queue_id\":\"0\",\"cudnn_fmha_backend_config\":{{\
         \"algorithm\":{{\"algo_id\":\"0\",\"math_type\":\"TENSOR_OP_MATH\",\"tuning_knobs\":\
         {{\"17\":\"1\",\"24\":\"0\"}},\"is_cudnn_frontend\":true,\"workspace_size\":\"0\"}},\
         \"fmha_scale\":{scale},\"intermediate_tensor_shape\":{{\"element_type\":\"{element_type}\",\
         \"dimensions\":[\"{batch}\",\"{heads}\",\"{query_sequence}\",\"{key_value_sequence}\"],\
         \"tuple_shapes\":[],\"layout\":{{\"dim_level_types\":[],\"dim_unique\":[],\"dim_ordered\":[],\
         \"minor_to_major\":[\"3\",\"2\",\"1\",\"0\"],\"tiles\":[],\"element_size_in_bits\":\"0\",\
         \"memory_space\":\"0\",\"index_primitive_type\":\"PRIMITIVE_TYPE_INVALID\",\
         \"pointer_primitive_type\":\"PRIMITIVE_TYPE_INVALID\",\
         \"dynamic_shape_metadata_prefix_bytes\":\"0\"}},\
         \"is_dynamic_dimension\":[false,false,false,false]}},\
         \"is_flash_attention\":true,\"mask_type\":\"{mask_type}\",\
         {dot_dimension_numbers},\
         \"dropout_rate\":{dropout_rate:?},\"seed\":\"{seed}\",\"sliding_window_length\":{sliding_window_length},\
         \"max_seg_per_batch\":1,\"is_paged_attention\":false}}}}",
    )
}

/// Returns the cuDNN fMHA custom call target name for the provided feature set. The name varies only with the bias
/// operand, dropout, and direction, as in `__cudnn$fmha[ScaleBias]Softmax[Dropout][Backward]`, because the backend
/// configuration and the operand shapes carry the padding, sliding windows, and grouped query head counts instead.
fn fused_attention_target_name(has_bias: bool, has_dropout: bool, backward: bool) -> String {
    format!(
        "__cudnn$fmha{}Softmax{}{}",
        if has_bias { "ScaleBias" } else { "" },
        if has_dropout { "Dropout" } else { "" },
        if backward { "Backward" } else { "" },
    )
}

/// Returns the cuDNN fMHA `mask_type` configuration value for the provided built-in mask and the presence of sequence
/// lengths. The padding mask kinds compose the built-in mask with the appended `i32[batch]` sequence length operands.
fn fused_attention_mask_type(causal: bool, has_sequence_lengths: bool) -> &'static str {
    match (causal, has_sequence_lengths) {
        (false, false) => "NO_MASK",
        (true, false) => "CAUSAL",
        (false, true) => "PADDING",
        (true, true) => "PADDING_CAUSAL",
    }
}

/// Returns the largest head dimension that cuDNN supports on every GPU architecture, for the fused kernels of
/// training when `training` is set (i.e., the forward kernel that returns the residual, and the backward kernel) and
/// for the forward kernel of inference otherwise. Its
/// [support matrix](https://docs.nvidia.com/cudnn/operations/Attention/#support-matrix) allows `256` for inference on
/// every architecture, and `128` for training on every architecture other than Hopper, which allows `256`.
fn fused_attention_portable_head_dimension_limit(training: bool) -> usize {
    if training { 128 } else { 256 }
}

/// Returns the sliding window length of the cuDNN fMHA configuration, which is the left radius of the local window
/// and the position itself, and zero without a window. A window whose length the 32-bit configuration cannot
/// represent admits every earlier position of every sequence, so it records no window and is causal masking instead,
/// which [`fused_attention_is_causal`] reports.
fn fused_attention_sliding_window_length(configuration: AttentionConfiguration) -> usize {
    configuration
        .local_window()
        .and_then(|(left, _)| left.checked_add(1))
        .filter(|length| *length <= i32::MAX as usize)
        .unwrap_or(0)
}

/// Returns whether the cuDNN fMHA configuration masks causally, which it does for causal attention and for a local
/// window that [`fused_attention_sliding_window_length`] cannot record. Such a window still hides every later
/// position, because the fused kernels only take windows whose right radius is zero, and that is exactly causal
/// masking.
fn fused_attention_is_causal(configuration: AttentionConfiguration) -> bool {
    configuration.causal()
        || (configuration.local_window().is_some() && fused_attention_sliding_window_length(configuration) == 0)
}

/// Checks one attention boundary against the semantic and physical requirements of the cuDNN fMHA adapter.
fn fused_attention_eligibility(
    configuration: AttentionConfiguration,
    input_structure: AttentionInputs<Placeholder>,
    input_types: &[ArrayType],
    target_platform: Option<&str>,
) -> Result<FmhaEligibility, Error> {
    // The right radius of a configuration with causal masking is always zero.
    if configuration.local_window().is_some_and(|(_, right)| right != 0) {
        return Ok(FmhaEligibility::Ineligible("a nonzero right local-window radius requires causal masking"));
    }
    if target_platform != Some("cuda") {
        return Ok(FmhaEligibility::Ineligible("the target platform is not CUDA"));
    }
    if !matches!(input_types[0].data_type(), DataType::BF16 | DataType::F16) {
        return Ok(FmhaEligibility::Ineligible("the operand data type is not `f16` or `bf16`"));
    }
    let [_, _, _, head_dimension] = attention_dimensions(&input_types[0])?;
    let Some(head_dimension) = head_dimension.value() else {
        return Ok(FmhaEligibility::Ineligible("the head dimension is not static"));
    };
    // cuDNN rejects an empty head dimension and an empty key/value sequence, for which the portable body returns
    // empty outputs and uniform attention over nothing, while it accepts an empty batch and an empty query sequence.
    if head_dimension == 0 {
        return Ok(FmhaEligibility::Ineligible("the head dimension is empty"));
    }
    if head_dimension % 8 != 0 {
        return Ok(FmhaEligibility::Ineligible("the head dimension is not divisible by eight"));
    }
    let [_, key_value_sequence, _, _] = attention_dimensions(&input_types[1])?;
    if key_value_sequence.value() == Some(0) {
        return Ok(FmhaEligibility::Ineligible("the key/value sequence is empty"));
    }
    if input_types[..3].iter().any(|r#type| r#type.static_shape().is_none())
        && input_structure.query_sequence_lengths.is_none()
        && input_structure.key_value_sequence_lengths.is_none()
    {
        return Ok(FmhaEligibility::Ineligible("bounded-dynamic operands require query or key/value sequence lengths"));
    }
    Ok(FmhaEligibility::Eligible)
}

/// Canonical input indices of one attention boundary.
fn attention_input_indices(input_structure: AttentionInputs<Placeholder>) -> AttentionInputs<usize> {
    AttentionInputs::from_parameters(input_structure, 0..input_structure.parameter_count()).unwrap()
}

/// Adds the implicit batch dimension required by the cuDNN `BTNH` ABI to one physical rank-3 operand.
fn normalize_fused_attention_operand<'b, 'c: 'b, 't: 'c>(
    value: ValueRef<'b, 'c, 't>,
    r#type: &ArrayType,
    block: &mut BlockRef<'b, 'c, 't>,
    location: LocationRef<'c, 't>,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    if r#type.rank() == 4 {
        return Ok(value);
    }
    let mut dimensions = vec![1];
    dimensions.extend(r#type.static_dimensions().unwrap());
    let normalized = block.append_operation(stable_hlo::reshape(value, dimensions.as_slice(), location)?)?;
    Ok(normalized.result(0)?.as_ref())
}

/// Broadcasts one physical bias or mask from its normalized rank-4 shape to the complete fMHA score shape.
fn broadcast_fused_attention_score_operand<'b, 'c: 'b, 't: 'c>(
    value: ValueRef<'b, 'c, 't>,
    r#type: &ArrayType,
    score_type: &ArrayType,
    block: &mut BlockRef<'b, 'c, 't>,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    let mut dimensions = vec![1; 4 - r#type.rank()];
    dimensions.extend(r#type.static_dimensions().unwrap());
    let value = if r#type.rank() == 4 {
        value
    } else {
        let reshaped = block.append_operation(stable_hlo::reshape(value, dimensions.as_slice(), location)?)?;
        reshaped.result(0)?.as_ref()
    };
    let broadcast = block.append_operation(stable_hlo::broadcast(
        value,
        score_type.lower(mlir_context, location)?,
        &[0, 1, 2, 3],
        location,
    )?)?;
    Ok(broadcast.result(0)?.as_ref())
}

/// Converts the optional Boolean mask to additive bias and combines it with the optional user bias at the physical
/// `[batch, heads, query_sequence, key_value_sequence]` score shape expected by cuDNN.
#[allow(clippy::too_many_arguments)]
fn prepare_fused_attention_bias<'b, 'c: 'b, 't: 'c>(
    inputs: &AttentionInputs<usize>,
    physical_inputs: &[ValueRef<'b, 'c, 't>],
    input_types: &[ArrayType],
    score_type: &ArrayType,
    block: &mut BlockRef<'b, 'c, 't>,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<Option<ValueRef<'b, 'c, 't>>, Error> {
    let bias = inputs
        .bias
        .map(|index| {
            // A broadcast keeps the element type of its input, so a bias with another data type is broadcast at its
            // own data type and only then converted to the data type of the scores.
            let bias = broadcast_fused_attention_score_operand(
                physical_inputs[index],
                &input_types[index].physical_bound_type()?,
                &score_type.clone().with_data_type(input_types[index].data_type()),
                block,
                mlir_context,
                location,
            )?;
            let bias_data_type = input_types[index].data_type();
            if bias_data_type == score_type.data_type() {
                return Ok::<_, Error>(bias);
            }

            // A finite bias beyond the range of the data type of the scores would become infinite there, where the
            // portable body keeps it finite, and a row of such biases would turn its softmax into NaNs. Finite biases
            // therefore saturate at the largest finite magnitude of that data type before they are converted, while
            // infinite biases and NaNs convert as they are. The saturation runs in the data type of an `f64` bias
            // and in `f32` for every other bias data type.
            let working_data_type = if bias_data_type == DataType::F64 { DataType::F64 } else { DataType::F32 };
            let working_tensor_type =
                score_type.clone().with_data_type(working_data_type).lower(mlir_context, location)?;
            let bias = if bias_data_type == working_data_type {
                bias
            } else {
                let widened = block.append_operation(stable_hlo::convert(bias, working_tensor_type, location)?)?;
                widened.result(0).unwrap().as_ref()
            };
            let limit = if score_type.data_type() == DataType::F16 { 65_504.0 } else { 3.389_531_389_251_535_5e38 };
            let scalar_type = ArrayType::scalar(working_data_type);
            let lower = scalar_type.lower_f64_splat(-limit, block, location)?;
            let upper = scalar_type.lower_f64_splat(limit, block, location)?;
            let saturated = block.append_operation(stable_hlo::clamp(lower, bias, upper, location)?)?;
            let saturated = saturated.result(0).unwrap().as_ref();
            let finite = block.append_operation(stable_hlo::is_finite(bias, location)?)?;
            let finite = finite.result(0).unwrap().as_ref();
            let bias = block.append_operation(stable_hlo::select(finite, saturated, bias, location)?)?;
            let bias = bias.result(0).unwrap().as_ref();
            let converted = block.append_operation(stable_hlo::convert(
                bias,
                score_type.lower(mlir_context, location)?,
                location,
            )?)?;
            Ok::<_, Error>(converted.result(0).unwrap().as_ref())
        })
        .transpose()?;
    let mask = inputs
        .mask
        .map(|index| {
            let mask = broadcast_fused_attention_score_operand(
                physical_inputs[index],
                &input_types[index].physical_bound_type()?,
                &score_type.clone().with_data_type(DataType::Boolean),
                block,
                mlir_context,
                location,
            )?;
            let zero = score_type.lower_f64_splat(0.0, block, location)?;
            // These are the pinned JAX/cuDNN wrapper's deliberately conservative finite mask sentinels. They avoid
            // a cuDNN subtraction bug that can surface when two values sit at the element type's extreme finite
            // magnitude.
            let masked_value = if score_type.data_type() == DataType::F16 { -32_768.0 } else { -2_199_023_255_552.0 };
            let masked = score_type.lower_f64_splat(masked_value, block, location)?;
            let selected = block.append_operation(stable_hlo::select(mask, zero, masked, location)?)?;
            Ok::<_, Error>(selected.result(0).unwrap().as_ref())
        })
        .transpose()?;
    match (bias, mask) {
        (Some(bias), Some(mask)) => {
            let combined = block.append_operation(stable_hlo::add(bias, mask, location)?)?;
            Ok(Some(combined.result(0)?.as_ref()))
        }
        (Some(bias), None) => Ok(Some(bias)),
        (None, Some(mask)) => Ok(Some(mask)),
        (None, None) => Ok(None),
    }
}

/// Synthesizes one full sequence length vector, with one entry per batch item, for the sequence axis of `source`.
#[allow(clippy::too_many_arguments)]
fn synthesize_fused_attention_sequence_lengths<'b, 'c: 'b, 't: 'c>(
    source: ValueRef<'b, 'c, 't>,
    source_axis: usize,
    batch: &Dimension,
    physical_batch: usize,
    block: &mut BlockRef<'b, 'c, 't>,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    let size = block.append_operation(stable_hlo::get_dimension_size(source, source_axis, location)?)?;
    let size = size.result(0)?.as_ref();
    let physical_type = attention_array_type(DataType::I32, &[physical_batch]);
    let lengths = block.append_operation(stable_hlo::broadcast(
        size,
        physical_type.lower(mlir_context, location)?,
        &[],
        location,
    )?)?;
    let mut lengths = lengths.result(0)?.as_ref();
    if matches!(batch, Dimension::Dynamic(_)) {
        let batch_size = block.append_operation(stable_hlo::get_dimension_size(source, 0, location)?)?;
        let batch_size = batch_size.result(0)?.as_ref();
        let logical_type = attention_array_type(DataType::I32, std::slice::from_ref(batch));
        let dynamic = block.append_operation(stable_hlo::set_dimension_size(
            lengths,
            batch_size,
            logical_type.lower(mlir_context, location)?,
            0,
            location,
        )?)?;
        lengths = dynamic.result(0)?.as_ref();
        lengths = logical_type.lower_padded_physical_storage(
            lengths,
            PhysicalStoragePadding::Constant(0.0),
            block,
            mlir_context,
            location,
        )?;
    }
    Ok(lengths)
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "cuda-13")]
    use half::bf16;
    use pretty_assertions::assert_eq;
    use ryft_core::{
        Array as CoreArray, ArrayOperation, DOT_PRODUCT_ATTENTION_COMPOSITE_VERSION,
        DOT_PRODUCT_ATTENTION_DIFFERENTIABLE_COMPOSITE_NAME, DeviceMesh, Differentiate, DimensionBounds,
        DimensionVariable, DomainTracingContext, EagerContext, FlatProgram, LogicalMesh, MeshAxis, MeshAxisType, Mul,
        ProjectedContext, Reduce, Sharding, ShardingDimension, Typed, Value, differentiable_dot_product_attention,
        dot_product_attention,
    };
    use ryft_mlir::Location;
    #[cfg(feature = "cuda-13")]
    use ryft_pjrt::{ClientOptions, GpuClientOptions, GpuMemoryAllocator, GpuPlatform};

    #[cfg(feature = "cuda-13")]
    use crate::Platform;
    use crate::sessions::tests::domain_mesh;
    #[cfg(feature = "cuda-13")]
    use crate::tests::values_from_bytes;
    use crate::tests::{cpu_client, execution_client, replicated_array, values_to_bytes};
    use crate::{Array, ProgramLoweringExtension, ProgramLoweringOptions, Session, Tracer};

    use super::*;

    /// Staged program together with its input and output types.
    type StagedProgram = (FlatProgram<Session>, Vec<ArrayType>, Vec<ArrayType>);

    /// Context whose values are eager XLA [`Array`]s.
    type ArrayContext = ProjectedContext<Session, ArrayType>;

    /// Context whose values are reference backend arrays.
    type ReferenceContext = EagerContext<CoreArray, ArrayOperation<CoreArray>>;

    /// Asserts that `actual` has the shape of `expected` and that their `f32` elements agree up to the rounding of
    /// the exponentials and divisions in the attention bodies.
    fn assert_matches_reference(actual: &Array, expected: &CoreArray) {
        assert_eq!(actual.r#type().shape(), expected.r#type().shape());
        let actual = actual.copy_to_host().unwrap().elements::<f32>().unwrap();
        let expected = expected.elements::<f32>().unwrap();
        assert_eq!(actual.len(), expected.len());
        for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
            assert!((actual - expected).abs() < 1e-5, "element {index} is {actual} but the reference is {expected}");
        }
    }

    /// Returns the array types of `types`.
    fn array_types(types: &[Type]) -> Vec<ArrayType> {
        types.iter().map(|r#type| <&ArrayType>::try_from(r#type).unwrap().clone()).collect()
    }

    /// Stages `calls` consecutive calls of one inference function with the provided configuration over inputs with
    /// the provided input structure and types, where each call attends the output of the previous one.
    fn forward_program(
        configuration: AttentionConfiguration,
        input_structure: AttentionInputs<Placeholder>,
        return_residual: bool,
        input_types: Vec<ArrayType>,
        calls: usize,
    ) -> StagedProgram {
        let attention = dot_product_attention::<Session>(configuration);
        let (output_types, program) = DomainTracingContext::<Session>::trace(
            |inputs: Vec<Tracer>| {
                let mut inputs = AttentionInputs::from_parameters(input_structure, inputs)?;
                let mut outputs = Vec::new();
                for _ in 0..calls {
                    outputs = if return_residual {
                        let (output, residual) = attention.call_with_residual(inputs.clone())?;
                        vec![output, residual]
                    } else {
                        vec![attention.call(inputs.clone())?]
                    };
                    inputs.query = outputs[0].clone();
                }
                Ok(outputs)
            },
            input_types.iter().cloned().map(Type::from).collect::<Vec<_>>(),
        )
        .unwrap();
        (program.into_flat_program(), input_types, array_types(&output_types))
    }

    /// Stages the reverse mode differentiation of one call of a training function with the provided configuration
    /// over inputs with the provided input structure and types, followed by the output cotangent. The program
    /// calls the forward definition with its residual and the backward definition, and its outputs are the attended
    /// output followed by the cotangents of the query, key, and value, and of a floating-point bias.
    fn training_program(
        configuration: AttentionConfiguration,
        input_structure: AttentionInputs<Placeholder>,
        input_types: Vec<ArrayType>,
    ) -> StagedProgram {
        let attention = differentiable_dot_product_attention::<Session>(configuration);
        let input_types = input_types.iter().cloned().chain([input_types[0].clone()]).collect::<Vec<_>>();
        let (output_types, program) = DomainTracingContext::<Session>::trace(
            |inputs: Vec<Tracer>| {
                let (output_cotangent, inputs) = inputs.split_last().unwrap();
                let inputs = AttentionInputs::from_parameters(input_structure, inputs.iter().cloned())?;
                let has_bias = inputs.bias.as_ref().is_some_and(|bias| {
                    <&ArrayType>::try_from(bias.r#type().as_ref()).unwrap().data_type().is_floating_point()
                });
                let (output, pullback) =
                    output_cotangent.domain().differentiate_at(inputs).vjp(|inputs| attention.call(inputs))?;
                let cotangents = pullback.apply_materialized(output_cotangent.clone())?;
                Ok([output, cotangents.query, cotangents.key, cotangents.value]
                    .into_iter()
                    .chain(cotangents.bias.filter(|_| has_bias))
                    .collect::<Vec<_>>())
            },
            input_types.iter().cloned().map(Type::from).collect::<Vec<_>>(),
        )
        .unwrap();
        (program.into_flat_program(), input_types, array_types(&output_types))
    }

    /// Returns the `[2, 4, heads, 8]` input types of attention over `data_type` arrays with `query_heads` query heads
    /// and `key_value_heads` key/value heads, followed by an optional bias `[1, query_heads, 4, 4]`
    /// that broadcasts along the batch dimension and an optional pair of `i32[2]` sequence lengths.
    fn extended_input_types(
        data_type: DataType,
        query_heads: usize,
        key_value_heads: usize,
        bias: bool,
        sequence_lengths: bool,
    ) -> (AttentionInputs<Placeholder>, Vec<ArrayType>) {
        let mut input_types = vec![
            attention_array_type(data_type, &[2, 4, query_heads, 8]),
            attention_array_type(data_type, &[2, 4, key_value_heads, 8]),
            attention_array_type(data_type, &[2, 4, key_value_heads, 8]),
        ];
        if bias {
            input_types.push(attention_array_type(data_type, &[1, query_heads, 4, 4]));
        }
        if sequence_lengths {
            input_types.extend([attention_array_type(DataType::I32, &[2]), attention_array_type(DataType::I32, &[2])]);
        }
        let input_structure = AttentionInputs {
            bias: bias.then_some(Placeholder),
            query_sequence_lengths: sequence_lengths.then_some(Placeholder),
            key_value_sequence_lengths: sequence_lengths.then_some(Placeholder),
            ..AttentionInputs::new(Placeholder, Placeholder, Placeholder)
        };
        (input_structure, input_types)
    }

    /// Lowers `program` for `target_platform`, returning its StableHLO module or the lowering error.
    fn lower(
        (program, input_types, output_types): &StagedProgram,
        target_platform: Option<&str>,
    ) -> Result<String, Error> {
        program
            .to_mlir(
                "main",
                &ProgramLoweringOptions::new()
                    .without_pruning()
                    .with_input_types(input_types)
                    .with_output_types(output_types)
                    .without_boundary_shardings()
                    .with_target_platform(target_platform),
            )
            .map(|module| module.into_stable_hlo())
    }

    #[test]
    fn test_fused_attention_for_call() {
        let operand_type = Type::from(attention_array_type(DataType::BF16, &[1, 4, 2, 8]));
        let f32_operand_type = Type::from(attention_array_type(DataType::F32, &[1, 4, 2, 8]));
        let state_type = Type::from(attention_array_type(DataType::U64, &[2]));
        let forward_types = vec![operand_type.clone(); 3];
        let select = |implementation: AttentionImplementation,
                      configuration: AttentionConfiguration,
                      input_structure: AttentionInputs<Placeholder>,
                      input_types: &[Type],
                      target_platform: Option<&str>| {
            let key = AttentionKey::Forward {
                configuration: configuration.with_implementation(implementation),
                input_structure,
                return_residual: false,
            };
            FusedAttention::for_call(
                &key.to_composite_key(),
                input_types,
                std::slice::from_ref(&operand_type),
                target_platform,
            )
        };
        let configuration = AttentionConfiguration::new().with_causal(true);
        let input_structure = AttentionInputs::new(Placeholder, Placeholder, Placeholder);

        // Eligible CUDA calls use the fused kernels unless the portable implementation is requested.
        for implementation in [AttentionImplementation::Automatic, AttentionImplementation::Fused] {
            assert!(matches!(
                select(implementation, configuration, input_structure, &forward_types, Some("cuda")),
                Ok(Some(FusedAttention::Forward {
                    configuration: selected,
                    input_structure: selected_input_structure,
                    return_residual: false,
                })) if selected == configuration.with_implementation(implementation)
                    && selected_input_structure == input_structure,
            ));
        }
        assert!(matches!(
            select(AttentionImplementation::Portable, configuration, input_structure, &forward_types, Some("cuda")),
            Ok(None),
        ));

        // The residual request of a forward key reaches the selected implementation.
        let residual_key = AttentionKey::Forward { configuration, input_structure, return_residual: true };
        assert!(matches!(
            FusedAttention::for_call(
                &residual_key.to_composite_key(),
                &forward_types,
                &[operand_type.clone(), Type::from(attention_array_type(DataType::BF16, &[1, 4, 2]))],
                Some("cuda"),
            ),
            Ok(Some(FusedAttention::Forward { return_residual: true, .. })),
        ));

        // Ineligible calls lower their body unless the fused kernels are requested, which reports why they are not.
        let f32_types = vec![f32_operand_type; 3];
        for (input_types, target_platform, reason) in [
            (&forward_types, None, "the target platform is not CUDA"),
            (&forward_types, Some("cpu"), "the target platform is not CUDA"),
            (&f32_types, Some("cuda"), "the operand data type is not `f16` or `bf16`"),
        ] {
            assert!(matches!(
                select(
                    AttentionImplementation::Automatic,
                    configuration,
                    input_structure,
                    input_types,
                    target_platform,
                ),
                Ok(None),
            ));
            assert!(matches!(
                select(AttentionImplementation::Fused, configuration, input_structure, input_types, target_platform),
                Err(Error::Lowering(LoweringError::UnsupportedOperation { operation, reason: message }))
                    if operation == DOT_PRODUCT_ATTENTION_COMPOSITE_NAME
                        && message == format!("the fused attention implementation is unavailable because {reason}"),
            ));
        }

        // Calls with a dropout state always lower their body, because the fused kernels cannot reproduce its mask.
        let dropout = configuration.with_dropout(0.5);
        let stateful = AttentionInputs { dropout_state: Some(Placeholder), ..input_structure };
        let stateful_types = forward_types.iter().cloned().chain([state_type]).collect::<Vec<_>>();
        assert!(matches!(
            select(AttentionImplementation::Automatic, dropout, stateful, &stateful_types, Some("cuda")),
            Ok(None),
        ));
        assert!(matches!(
            select(AttentionImplementation::Fused, dropout, stateful, &stateful_types, Some("cuda")),
            Err(Error::Lowering(LoweringError::UnsupportedOperation { reason, .. }))
                if reason
                    == "the fused attention implementation is unavailable because the fused kernels cannot reproduce \
                        the dropout mask of a dropout state; omit the dropout state to use the fused kernels' own mask",
        ));
        assert!(matches!(
            select(AttentionImplementation::Automatic, dropout, input_structure, &forward_types, Some("cuda")),
            Ok(Some(FusedAttention::Forward { .. })),
        ));

        // Backward definitions select the fused backward kernels.
        let backward_types = forward_types
            .iter()
            .cloned()
            .chain([
                operand_type.clone(),
                Type::from(attention_array_type(DataType::BF16, &[1, 4, 2])),
                operand_type.clone(),
            ])
            .collect::<Vec<_>>();
        let backward_key = AttentionKey::Backward { configuration, input_structure }.to_composite_key();
        assert!(matches!(
            FusedAttention::for_call(&backward_key, &backward_types, &forward_types, Some("cuda")),
            Ok(Some(FusedAttention::Backward { .. })),
        ));

        // Other composites, malformed attention keys, and boundaries that do not match their key are declined.
        assert!(matches!(
            FusedAttention::for_call(&CompositeKey::new("ryft.other", 1), &forward_types, &forward_types, Some("cuda"),),
            Ok(None),
        ));
        let malformed =
            CompositeKey::new(DOT_PRODUCT_ATTENTION_COMPOSITE_NAME, DOT_PRODUCT_ATTENTION_COMPOSITE_VERSION);
        assert!(
            matches!(FusedAttention::for_call(&malformed, &forward_types, &forward_types, Some("cuda")), Ok(None),)
        );
        assert!(matches!(
            select(
                AttentionImplementation::Automatic,
                configuration,
                input_structure,
                &forward_types[..2],
                Some("cuda"),
            ),
            Ok(None),
        ));
        let differentiable_key = CompositeKey::new(DOT_PRODUCT_ATTENTION_DIFFERENTIABLE_COMPOSITE_NAME, 1);
        assert!(matches!(
            FusedAttention::for_call(&differentiable_key, &forward_types, &forward_types, Some("cuda")),
            Ok(None),
        ));
    }

    #[test]
    fn test_fused_attention_for_call_head_dimension_limits() {
        // cuDNN supports head dimensions up to a limit that depends on the GPU architecture, which lowering does not
        // know. The automatic implementation therefore selects the fused kernels up to the limit of every
        // architecture, which is `256` for inference and `128` for the kernels of training, and the portable body
        // beyond it. A request for the fused kernels is passed on to cuDNN for every head dimension.
        let automatic = AttentionConfiguration::new().with_scale(0.125);
        let fused = automatic.with_implementation(AttentionImplementation::Fused);
        let input_structure = AttentionInputs::new(Placeholder, Placeholder, Placeholder);
        let is_fused = |configuration: AttentionConfiguration, head_dimension: usize, return_residual: bool| {
            let input_types = vec![attention_array_type(DataType::BF16, &[1, 4, 2, head_dimension]); 3];
            let program = forward_program(configuration, input_structure, return_residual, input_types, 1);
            lower(&program, Some("cuda")).unwrap().contains("stablehlo.custom_call @__cudnn$fmha")
        };
        for (head_dimension, return_residual, selected) in [
            (128, false, true),
            (256, false, true),
            (264, false, false),
            (1024, false, false),
            (128, true, true),
            (136, true, false),
            (256, true, false),
        ] {
            assert_eq!(is_fused(automatic, head_dimension, return_residual), selected, "{head_dimension}");
            assert!(is_fused(fused, head_dimension, return_residual), "{head_dimension}");
        }
    }

    #[test]
    fn test_fused_attention_for_call_fused_unavailable() {
        // Requesting the fused kernels for calls that they cannot implement reports why instead of silently lowering
        // the portable body (e.g., `f32` inputs on CUDA, any inputs without a CUDA target, a dropout state, an empty
        // head dimension or key/value sequence, or a padded right local window).
        let fused = AttentionConfiguration::new()
            .with_scale(0.125)
            .with_causal(true)
            .with_implementation(AttentionImplementation::Fused);
        let (input_structure, input_types) = extended_input_types(DataType::F32, 2, 2, false, false);
        let program = forward_program(fused, input_structure, false, input_types.clone(), 1);
        for (target_platform, reason) in
            [(Some("cuda"), "the operand data type is not `f16` or `bf16`"), (None, "the target platform is not CUDA")]
        {
            assert!(matches!(
                lower(&program, target_platform),
                Err(Error::Lowering(LoweringError::UnsupportedOperation { operation, reason: message }))
                    if operation == DOT_PRODUCT_ATTENTION_COMPOSITE_NAME
                        && message == format!("the fused attention implementation is unavailable because {reason}"),
            ));
        }
        assert!(matches!(
            lower(&training_program(fused, input_structure, input_types), Some("cuda")),
            Err(Error::Lowering(LoweringError::UnsupportedOperation { reason, .. }))
                if reason == "the fused attention implementation is unavailable because the operand data type is not `f16` or `bf16`",
        ));

        let (input_structure, input_types) = extended_input_types(DataType::BF16, 2, 2, false, false);
        let state_type = attention_array_type(DataType::U64, &[2]);
        let stateful_types = input_types.into_iter().chain([state_type]).collect::<Vec<_>>();
        let stateful = AttentionInputs { dropout_state: Some(Placeholder), ..input_structure };
        let program = forward_program(fused.with_dropout(0.5), stateful, false, stateful_types, 1);
        assert!(matches!(
            lower(&program, Some("cuda")),
            Err(Error::Lowering(LoweringError::UnsupportedOperation { reason, .. }))
                if reason
                    == "the fused attention implementation is unavailable because the fused kernels cannot reproduce the dropout mask of a dropout \
                        state; omit the dropout state to use the fused kernels' own mask",
        ));

        // cuDNN rejects an empty head dimension and an empty key/value sequence.
        for (query_dimensions, key_value_dimensions, reason) in [
            ([2, 4, 2, 0], [2, 4, 2, 0], "the head dimension is empty"),
            ([2, 4, 2, 8], [2, 0, 2, 8], "the key/value sequence is empty"),
        ] {
            let query_type = attention_array_type(DataType::BF16, &query_dimensions);
            let key_value_type = attention_array_type(DataType::BF16, &key_value_dimensions);
            let program = forward_program(
                fused,
                AttentionInputs::new(Placeholder, Placeholder, Placeholder),
                false,
                vec![query_type, key_value_type.clone(), key_value_type],
                1,
            );
            assert!(matches!(
                lower(&program, Some("cuda")),
                Err(Error::Lowering(LoweringError::UnsupportedOperation { operation, reason: message }))
                    if operation == DOT_PRODUCT_ATTENTION_COMPOSITE_NAME
                        && message == format!("the fused attention implementation is unavailable because {reason}"),
            ));
        }

        // The fused kernels have no right local window radius. Causal masking makes that radius zero, so only a
        // configuration without it can request one.
        let (input_structure, input_types) = extended_input_types(DataType::BF16, 2, 2, false, true);
        let windowed = fused.with_causal(false).with_local_window((2, 1));
        let program = forward_program(windowed, input_structure, false, input_types, 1);
        assert!(matches!(
            lower(&program, Some("cuda")),
            Err(Error::Lowering(LoweringError::UnsupportedOperation { reason, .. }))
                if reason == "the fused attention implementation is unavailable because a nonzero right local-window radius requires causal masking",
        ));
    }

    #[test]
    fn test_attention_configuration_lower_fused() {
        // Qualifying causal BF16 attention uses the cuDNN fMHA ABI and preserves the causal mask, while the unmasked
        // F16 form uses the same target with `NO_MASK`.
        for (data_type, causal, mask_type, element_type) in
            [(DataType::BF16, true, "CAUSAL", "BF16"), (DataType::F16, false, "NO_MASK", "F16")]
        {
            let configuration = AttentionConfiguration::new().with_scale(0.125).with_causal(causal);
            let input_types = vec![attention_array_type(data_type, &[1, 4, 2, 8]); 3];
            let module = lower(
                &forward_program(
                    configuration,
                    AttentionInputs::new(Placeholder, Placeholder, Placeholder),
                    false,
                    input_types,
                    1,
                ),
                Some("cuda"),
            )
            .unwrap();
            assert!(module.contains("stablehlo.custom_call @__cudnn$fmhaSoftmax("));
            assert!(module.contains(mask_type));
            assert!(module.contains(element_type));
            assert!(module.contains("\\22dropout_rate\\22:0.0,\\22seed\\22:\\2242\\22"));
            assert!(!module.contains("stablehlo.exponential"));
        }

        // A broadcastable bias is expanded to the physical score shape before entering the `ScaleBias` ABI.
        let (input_structure, input_types) = extended_input_types(DataType::BF16, 2, 2, true, false);
        let configuration = AttentionConfiguration::new().with_scale(0.125).with_causal(true);
        let module =
            lower(&forward_program(configuration, input_structure, false, input_types, 1), Some("cuda")).unwrap();
        assert!(module.contains("stablehlo.broadcast_in_dim %arg3"));
        assert!(module.contains("stablehlo.custom_call @__cudnn$fmhaScaleBiasSoftmax("));
        assert!(module.contains("tensor<2x2x4x4xbf16>"));

        // A bias with another data type is broadcast at its own data type, because a broadcast keeps the element type
        // of its input, and it is then converted to the data type of the scores. Its finite elements saturate at the
        // largest finite magnitude of that data type first, so that they stay finite like in the portable body.
        let (input_structure, mut input_types) = extended_input_types(DataType::BF16, 2, 2, true, false);
        input_types[3] = attention_array_type(DataType::F32, &[1, 2, 4, 4]);
        let module =
            lower(&forward_program(configuration, input_structure, false, input_types, 1), Some("cuda")).unwrap();
        assert!(module.contains("(tensor<1x2x4x4xf32>) -> tensor<2x2x4x4xf32>"));
        assert!(module.contains("stablehlo.constant dense<3.38953139E+38> : tensor<f32>"), "{module}");
        assert!(module.contains("stablehlo.clamp"));
        assert!(module.contains("stablehlo.is_finite"));
        assert!(module.contains("(tensor<2x2x4x4xf32>) -> tensor<2x2x4x4xbf16>"));
        assert!(module.contains("stablehlo.custom_call @__cudnn$fmhaScaleBiasSoftmax("));

        // An integer bias saturates in `f32`, and an `f16` bias of `bf16` attention too.
        for (bias_data_type, query_data_type, limit) in [
            (DataType::I32, DataType::F16, "6.550400e+04"),
            (DataType::F64, DataType::F16, "6.550400e+04"),
            (DataType::F16, DataType::BF16, "3.38953139E+38"),
        ] {
            let (input_structure, mut input_types) = extended_input_types(query_data_type, 2, 2, true, false);
            input_types[3] = attention_array_type(bias_data_type, &[1, 2, 4, 4]);
            let module =
                lower(&forward_program(configuration, input_structure, false, input_types, 1), Some("cuda")).unwrap();
            assert!(module.contains(format!("stablehlo.constant dense<{limit}>").as_str()), "{module}");
            assert!(module.contains("stablehlo.clamp"));
        }

        // Residual attention carries both length vectors and returns the `f32` kernel residual in its `BTN` form
        // without rounding it to the query data type.
        let (input_structure, input_types) = extended_input_types(DataType::BF16, 2, 2, false, true);
        let program = forward_program(configuration, input_structure, true, input_types.clone(), 1);
        assert_eq!(program.2, vec![input_types[0].clone(), attention_array_type(DataType::F32, &[2, 4, 2])]);
        let module = lower(&program, Some("cuda")).unwrap();
        assert!(module.contains("stablehlo.custom_call @__cudnn$fmhaSoftmax("));
        assert!(module.contains("PADDING_CAUSAL"));
        assert!(module.contains("tensor<2x2x4xf32>"));
        assert!(module.contains("-> tensor<2x4x2xf32>"));
        assert!(!module.contains("tensor<2x4x2xbf16>"));

        // Dropout without a dropout state selects the dropout target with the default seed, and a left local window
        // records its exclusive length.
        let (input_structure, input_types) = extended_input_types(DataType::BF16, 2, 2, false, false);
        let dropout = configuration.with_local_window((1, 0)).with_dropout(0.5);
        let module = lower(&forward_program(dropout, input_structure, false, input_types, 1), Some("cuda")).unwrap();
        assert!(module.contains("stablehlo.custom_call @__cudnn$fmhaSoftmaxDropout("));
        assert!(module.contains("\\22dropout_rate\\22:0.5,\\22seed\\22:\\2242\\22,\\22sliding_window_length\\22:2"));

        // A left radius whose window length is not representable admits every earlier position, so it records no
        // window. Its zero right radius still hides every later position, which is causal masking, including for a
        // configuration that does not request it.
        let (input_structure, input_types) = extended_input_types(DataType::BF16, 2, 2, false, false);
        let unbounded = AttentionConfiguration::new().with_scale(0.125).with_local_window((usize::MAX, 0));
        let module = lower(&forward_program(unbounded, input_structure, false, input_types, 1), Some("cuda")).unwrap();
        assert!(module.contains("\\22sliding_window_length\\22:0"));
        assert!(module.contains("CAUSAL"));
        assert!(!module.contains("NO_MASK"));
        let (input_structure, input_types) = extended_input_types(DataType::BF16, 2, 2, false, false);
        let unbounded = configuration.with_local_window((usize::MAX, 0));
        let module = lower(&forward_program(unbounded, input_structure, false, input_types.clone(), 1), Some("cuda"));
        assert!(module.unwrap().contains("\\22sliding_window_length\\22:0"));
        let unbounded = unbounded.with_implementation(AttentionImplementation::Fused);
        let module = lower(&training_program(unbounded, input_structure, input_types), Some("cuda")).unwrap();
        assert!(module.contains("\\22sliding_window_length\\22:0"));
        assert!(!module.contains("\\22sliding_window_length\\22:1"));
    }

    #[cfg(feature = "cuda-13")]
    #[test]
    fn test_fused_attention_saturates_wide_bias_on_cuda() {
        // An `f32` bias of `1e6` is finite but beyond the range of `f16`, where it would be infinite and turn the
        // softmax of its row into NaNs. The fused kernels receive it saturated at the largest finite `f16` instead,
        // which still attends only to the first key/value position, like the portable body does with the bias itself.
        let client = Platform::Cuda
            .client(Some(ClientOptions::GPU(GpuClientOptions {
                platform: Some(GpuPlatform::CUDA),
                allocator: GpuMemoryAllocator::CudaAsync { memory_fraction_to_preallocate: None },
                ..Default::default()
            })))
            .unwrap();
        let session = Session::builder().client(&client).build().unwrap();
        let mesh = domain_mesh(&client, "x", 1);
        let halves = |dimensions: &[usize], values: &[f32]| {
            let values = values.iter().copied().map(half::f16::from_f32).collect::<Vec<_>>();
            replicated_array(&session, &mesh, DataType::F16, dimensions, values_to_bytes(values.as_slice()).as_slice())
        };
        let values = (0..16).map(|index| if index < 8 { 1.0 } else { 2.0 }).collect::<Vec<_>>();
        for implementation in [AttentionImplementation::Fused, AttentionImplementation::Portable] {
            let function = dot_product_attention::<ArrayContext>(
                AttentionConfiguration::new().with_implementation(implementation),
            );
            let inputs = AttentionInputs {
                bias: Some(replicated_array(
                    &session,
                    &mesh,
                    DataType::F32,
                    &[1, 1, 1, 2],
                    values_to_bytes(&[1e6f32, 0.0]).as_slice(),
                )),
                ..AttentionInputs::new(
                    halves(&[1, 1, 1, 8], &[0.0; 8]),
                    halves(&[1, 2, 1, 8], &[0.0; 16]),
                    halves(&[1, 2, 1, 8], values.as_slice()),
                )
            };
            let output = function.call(inputs).unwrap().copy_to_host_bytes().unwrap();
            let output = values_from_bytes::<half::f16>(&output).into_iter().map(half::f16::to_f32).collect::<Vec<_>>();
            assert_eq!(output, vec![1.0; 8], "{implementation}");
        }
    }

    #[cfg(feature = "cuda-13")]
    #[test]
    fn test_fused_attention_declines_empty_inputs_on_cuda() {
        // cuDNN rejects an empty head dimension and an empty key/value sequence, so the automatic implementation
        // evaluates the portable body for them. The scores of an empty head dimension are zero, so each query row
        // attends uniformly to the three key/value positions and its residual is `log(3)`, and a query row that has
        // no key/value position to attend to has the residual of an empty sum of exponentials.
        let client = Platform::Cuda
            .client(Some(ClientOptions::GPU(GpuClientOptions {
                platform: Some(GpuPlatform::CUDA),
                allocator: GpuMemoryAllocator::CudaAsync { memory_fraction_to_preallocate: None },
                ..Default::default()
            })))
            .unwrap();
        let session = Session::builder().client(&client).build().unwrap();
        let mesh = domain_mesh(&client, "x", 1);
        let function = dot_product_attention::<ArrayContext>(AttentionConfiguration::new());
        for (query_dimensions, key_value_dimensions, expected_residual) in [
            ([1, 2, 1, 0], [1, 3, 1, 0], [3f32.ln(), 3f32.ln()]),
            ([1, 2, 1, 8], [1, 0, 1, 8], [f32::NEG_INFINITY, f32::NEG_INFINITY]),
        ] {
            let device = |dimensions: &[usize]| {
                let bytes = vec![0u8; 2 * dimensions.iter().product::<usize>()];
                replicated_array(&session, &mesh, DataType::BF16, dimensions, bytes.as_slice())
            };
            let (output, residual) = function
                .call_with_residual(AttentionInputs::new(
                    device(&query_dimensions),
                    device(&key_value_dimensions),
                    device(&key_value_dimensions),
                ))
                .unwrap();
            assert_eq!(output.r#type().static_shape().unwrap().dimensions(), query_dimensions.as_slice());
            assert_eq!(residual.copy_to_host().unwrap().elements::<f32>().unwrap(), expected_residual);
        }
    }

    #[test]
    fn test_attention_configuration_lower_fused_backward() {
        // Fused training stages the forward kernels with their residual and the backward kernels, which restore the
        // input cotangents and sum the score-shaped bias cotangent to the bias shape.
        let (input_structure, input_types) = extended_input_types(DataType::BF16, 2, 2, true, false);
        let configuration = AttentionConfiguration::new()
            .with_scale(0.125)
            .with_causal(true)
            .with_implementation(AttentionImplementation::Fused);
        let program = training_program(configuration, input_structure, input_types.clone());
        assert_eq!(
            program.2,
            vec![
                input_types[0].clone(),
                input_types[0].clone(),
                input_types[1].clone(),
                input_types[2].clone(),
                input_types[3].clone(),
            ],
        );
        let module = lower(&program, Some("cuda")).unwrap();
        assert!(module.contains("stablehlo.custom_call @__cudnn$fmhaScaleBiasSoftmax("));
        assert!(module.contains("stablehlo.custom_call @__cudnn$fmhaScaleBiasSoftmaxBackward("));
        assert!(module.contains("stablehlo.reduce"));
        assert!(module.contains("tensor<1x2x4x4xbf16>"));
        assert!(!module.contains("stablehlo.exponential"));

        // The cotangent of a bias with another data type returns to the shape of the bias before it is converted to
        // that data type, because a conversion keeps the shape of its input.
        let mut mixed_input_types = input_types.clone();
        mixed_input_types[3] = attention_array_type(DataType::F32, &[1, 2, 4, 4]);
        let program = training_program(configuration, input_structure, mixed_input_types.clone());
        assert_eq!(program.2.last(), Some(&mixed_input_types[3]));
        let module = lower(&program, Some("cuda")).unwrap();
        assert!(module.contains("stablehlo.custom_call @__cudnn$fmhaScaleBiasSoftmaxBackward("));
        assert!(module.contains("(tensor<1x2x4x4xbf16>) -> tensor<1x2x4x4xf32>"));

        // The automatic training implementation is portable, so it never uses the fused kernels.
        let configuration = configuration.with_implementation(AttentionImplementation::Automatic);
        let module = lower(&training_program(configuration, input_structure, input_types), Some("cuda")).unwrap();
        assert!(!module.contains("__cudnn$fmha"));
        assert!(module.contains("stablehlo.exponential"));
    }

    #[test]
    fn test_attention_configuration_lower_fused_seeded_dropout() -> Result<(), Error> {
        let (input_structure, input_types) = extended_input_types(DataType::BF16, 2, 2, false, false);
        let configuration = AttentionConfiguration::new()
            .with_implementation(AttentionImplementation::Fused)
            .with_dropout(0.5)
            .with_dropout_seed(i64::MAX);
        let module = lower(&training_program(configuration, input_structure, input_types), Some("cuda"))?;

        // Both directions must receive the exact same seed, even when it exceeds the integer precision of f64.
        for target in ["__cudnn$fmhaSoftmaxDropout", "__cudnn$fmhaSoftmaxDropoutBackward"] {
            let custom_call = format!("stablehlo.custom_call @{target}(");
            let seed = format!("\\22seed\\22:\\22{}\\22", i64::MAX);
            assert!(module.lines().any(|line| line.contains(&custom_call) && line.contains(&seed)), "{module}");
        }
        Ok(())
    }

    #[cfg(feature = "cuda-13")]
    #[test]
    fn test_fused_attention_backward_matches_reference_backend_on_cuda() {
        // Both `bf16` scores are `1000`, so the residual of the fused forward kernels is `1000 + log(2)`, which `f32`
        // keeps and `bf16` would round to `1000`. The fused backward kernels consume the residual exactly as the
        // forward kernels returned it, so their gradients agree with the portable gradients of the reference backend.
        // Probabilities that were reconstructed from a rounded residual would be one instead of one half, which would
        // double the value gradient.
        let client = Platform::Cuda
            .client(Some(ClientOptions::GPU(GpuClientOptions {
                platform: Some(GpuPlatform::CUDA),
                allocator: GpuMemoryAllocator::CudaAsync { memory_fraction_to_preallocate: None },
                ..Default::default()
            })))
            .unwrap();
        let session = Session::builder().client(&client).build().unwrap();
        let mesh = domain_mesh(&client, "x", 1);
        let reference = |dimensions: &[usize], elements: &[f32]| {
            let elements = elements.iter().copied().map(bf16::from_f32).collect::<Vec<_>>();
            CoreArray::from_elements(ArrayType::new_static(DataType::BF16, dimensions.to_vec()), elements.as_slice())
                .unwrap()
        };
        let device = |value: &CoreArray| {
            let r#type = value.r#type();
            let dimensions = r#type.static_shape().unwrap().dimensions().to_vec();
            replicated_array(&session, &mesh, r#type.data_type(), &dimensions, value.logical_bytes().as_slice())
        };
        let query = reference(&[1, 1, 1, 8], &[125.0; 8]);
        let key = reference(&[1, 2, 1, 8], &[1.0; 16]);
        let value =
            reference(&[1, 2, 1, 8], &[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let configuration = AttentionConfiguration::new().with_scale(1.0);

        // Requesting the fused implementation never falls back to the portable body, so this call runs the kernels.
        let function = differentiable_dot_product_attention::<ArrayContext>(
            configuration.with_implementation(AttentionImplementation::Fused),
        );
        let inputs = AttentionInputs::new(device(&query), device(&key), device(&value));
        let context = inputs.query.domain();
        let (loss, gradients) = context
            .differentiate_at(inputs)
            .value_and_gradient(|inputs| {
                function.call(inputs).unwrap().reduce(&[0, 1, 2, 3], ReductionKind::Sum).unwrap()
            })
            .unwrap();

        let reference_function = differentiable_dot_product_attention::<ReferenceContext>(
            configuration.with_implementation(AttentionImplementation::Portable),
        );
        let (reference_loss, reference_gradients) = ReferenceContext::new()
            .differentiate_at(AttentionInputs::new(query, key, value))
            .value_and_gradient(|inputs| {
                reference_function.call(inputs).unwrap().reduce(&[0, 1, 2, 3], ReductionKind::Sum).unwrap()
            })
            .unwrap();
        assert_eq!(reference_loss.to_f64s(), vec![4.0]);
        assert_eq!(reference_gradients.value.to_f64s(), [vec![0.5; 8], vec![0.5; 8]].concat());
        assert_eq!(reference_gradients.key.to_f64s(), [vec![250.0; 8], vec![-250.0; 8]].concat());

        // The fused kernels are not bit-identical to the portable composition, so each comparison uses an explicit
        // tolerance for the magnitude of its values.
        for (actual, expected, tolerance) in [
            (&loss, &reference_loss, 0.05),
            (&gradients.query, &reference_gradients.query, 0.25),
            (&gradients.key, &reference_gradients.key, 5.0),
            (&gradients.value, &reference_gradients.value, 0.05),
        ] {
            assert_eq!(actual.r#type().shape(), expected.r#type().shape());
            let actual = actual
                .copy_to_host()
                .unwrap()
                .elements::<bf16>()
                .unwrap()
                .into_iter()
                .map(|value| f64::from(value.to_f32()))
                .collect::<Vec<_>>();
            for (index, (actual, expected)) in actual.iter().zip(expected.to_f64s()).enumerate() {
                assert!(
                    (actual - expected).abs() <= tolerance,
                    "element {index} is {actual} but the reference is {expected}",
                );
            }
        }
    }

    #[test]
    fn test_fused_attention_lowering_rule_replacement() {
        let operand_type = Type::from(attention_array_type(DataType::BF16, &[1, 4, 2, 8]));
        let input_types = vec![operand_type.clone(); 3];
        let replacement = |implementation: AttentionImplementation, target_platform: Option<&str>| {
            let key = AttentionKey::Forward {
                configuration: AttentionConfiguration::new().with_causal(true).with_implementation(implementation),
                input_structure: AttentionInputs::new(Placeholder, Placeholder, Placeholder),
                return_residual: false,
            };
            FusedAttentionLoweringRule.replacement(
                &key.to_composite_key(),
                &input_types,
                std::slice::from_ref(&operand_type),
                target_platform,
            )
        };

        // A call that explicitly requests the fused kernels requires them, while a call whose kernels the automatic
        // selection chose may run its portable body instead.
        assert!(matches!(
            replacement(AttentionImplementation::Fused, Some("cuda")),
            Ok(CompositeReplacement::Required),
        ));
        assert!(matches!(
            replacement(AttentionImplementation::Automatic, Some("cuda")),
            Ok(CompositeReplacement::Optional),
        ));

        // A request for kernels that cannot implement the call reports why, and declined calls lower their body.
        assert!(matches!(
            replacement(AttentionImplementation::Fused, Some("cpu")),
            Err(Error::Lowering(LoweringError::UnsupportedOperation { operation, reason }))
                if operation == DOT_PRODUCT_ATTENTION_COMPOSITE_NAME
                    && reason == "the fused attention implementation is unavailable because the target platform is not \
                        CUDA",
        ));
        assert!(matches!(replacement(AttentionImplementation::Automatic, Some("cpu")), Ok(CompositeReplacement::None)));
        assert!(matches!(replacement(AttentionImplementation::Portable, Some("cuda")), Ok(CompositeReplacement::None)));
        assert!(matches!(
            FusedAttentionLoweringRule.replacement(
                &CompositeKey::new("ryft.other", 1),
                &input_types,
                &[],
                Some("cuda"),
            ),
            Ok(CompositeReplacement::None),
        ));
    }

    #[test]
    fn test_portable_attention() {
        // Without target information, repeated calls share one function that contains the portable body (i.e., the
        // score dot, causal mask, stable softmax, value dot, and final layout restoration).
        let configuration = AttentionConfiguration::new().with_scale(0.125).with_causal(true);
        let input_types = vec![attention_array_type(DataType::F32, &[1, 4, 2, 8]); 3];
        let program = forward_program(
            configuration,
            AttentionInputs::new(Placeholder, Placeholder, Placeholder),
            false,
            input_types.clone(),
            2,
        );
        let module = program.0.to_rendered_mlir("main", &ProgramLoweringOptions::new()).unwrap();
        assert_eq!(module.matches("func.func private @ryft.dot_product_attention.v1(").count(), 1);
        assert_eq!(module.matches("call @ryft.dot_product_attention.v1(").count(), 2);
        assert_eq!(module.matches("stablehlo.dot_general").count(), 2);
        assert!(module.contains("stablehlo.compare LE"));
        assert!(module.contains("stablehlo.exponential"));
        assert!(!module.contains("__cudnn$fmha"));

        // `f32` inputs, unaligned head dimensions, and `f8` inputs do not qualify for the fused kernels, so even CUDA
        // targets lower the portable body, which converts narrow inputs for its `f32` softmax.
        for (data_type, head_dimension) in [(DataType::F32, 8), (DataType::BF16, 4), (DataType::F8E4M3FN, 8)] {
            let input_types = vec![attention_array_type(data_type, &[1, 4, 2, head_dimension]); 3];
            let program = forward_program(
                configuration,
                AttentionInputs::new(Placeholder, Placeholder, Placeholder),
                false,
                input_types,
                1,
            );
            let module = lower(&program, Some("cuda")).unwrap();
            assert!(!module.contains("fmha"));
            assert!(module.contains("stablehlo.dot_general"));
        }

        // Grouped query expansion, a broadcast bias, causal and local masking, and the residual all live in the body.
        let (input_structure, input_types) = extended_input_types(DataType::F32, 4, 2, true, false);
        let program = forward_program(configuration.with_local_window((1, 0)), input_structure, true, input_types, 1);
        let module = lower(&program, None).unwrap();
        assert!(module.contains("stablehlo.broadcast_in_dim"));
        assert!(module.contains("stablehlo.reshape"));
        assert!(module.contains("stablehlo.and"));
        assert!(module.contains("stablehlo.log"));
        assert_eq!(
            program.2,
            vec![attention_array_type(DataType::F32, &[2, 4, 4, 8]), attention_array_type(DataType::F32, &[2, 4, 4])],
        );

        // The backward body recomputes the normalized probabilities and reduces the grouped key and value cotangents
        // and the broadcast bias cotangent.
        let (input_structure, input_types) = extended_input_types(DataType::F32, 4, 2, true, false);
        let module = lower(&training_program(configuration, input_structure, input_types), None).unwrap();
        assert!(module.matches("stablehlo.dot_general").count() >= 6);
        assert!(module.contains("stablehlo.exponential"));
        assert!(module.contains("tensor<1x4x4x4xf32>"));
        assert!(!module.contains("__cudnn$fmha"));
    }

    #[test]
    fn test_portable_attention_matches_reference_backend() {
        let client = execution_client();
        let session = Session::builder().client(client).build().unwrap();
        let mesh = domain_mesh(client, "x", 1);
        let query_values = (0..12).map(|index| (index as f32 - 5.0) * 0.25).collect::<Vec<_>>();
        let key_values = (0..12).map(|index| ((index * 5 % 13) as f32 - 6.0) * 0.25).collect::<Vec<_>>();
        let value_values = (0..12).map(|index| ((index * 3 % 7) as f32 - 3.0) * 0.5).collect::<Vec<_>>();
        let device = |values: &[f32]| {
            replicated_array(&session, &mesh, DataType::F32, &[1, 3, 2, 2], values_to_bytes(values).as_slice())
        };
        let reference = |values: &[f32]| {
            CoreArray::from_elements(ArrayType::new_static(DataType::F32, [1, 3, 2, 2]), values).unwrap()
        };
        let explicit_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let explicit_device_mesh = DeviceMesh::new(explicit_mesh.clone(), mesh.devices().to_vec()).unwrap();
        let placed = |values: &[f32], axis: Option<usize>| {
            let mut placements = vec![ShardingDimension::Replicated; 4];
            if let Some(axis) = axis {
                placements[axis] = ShardingDimension::sharded(["x"]);
            }
            let r#type = ArrayType::new_static(DataType::F32, [1, 3, 2, 2])
                .with_sharding(Sharding::new(explicit_mesh.clone(), placements).unwrap())
                .unwrap();
            Array::from_host_buffer(&session, r#type, explicit_device_mesh.clone(), None, values_to_bytes(values))
                .unwrap()
        };
        for configuration in [
            AttentionConfiguration::new().with_scale(0.5),
            AttentionConfiguration::new().with_scale(0.5).with_causal(true).with_local_window((1, 0)),
        ] {
            let output = dot_product_attention::<ArrayContext>(configuration)
                .call(AttentionInputs::new(device(&query_values), device(&key_values), device(&value_values)))
                .unwrap();
            let reference_output = dot_product_attention::<ReferenceContext>(configuration)
                .call(AttentionInputs::new(reference(&query_values), reference(&key_values), reference(&value_values)))
                .unwrap();
            assert_matches_reference(&output, &reference_output);

            // A key that an explicit mesh axis shards along its sequence shards the scores along the dimension over
            // which the softmax reduces its maximum, and that maximum then reduces total order keys for every
            // target. One device is enough to compile them on the execution platform of the test.
            let output = dot_product_attention::<ArrayContext>(configuration)
                .call(AttentionInputs::new(
                    placed(&query_values, None),
                    placed(&key_values, Some(1)),
                    placed(&value_values, None),
                ))
                .unwrap();
            assert_matches_reference(&output, &reference_output);
        }
    }

    #[test]
    fn test_portable_attention_backward_matches_reference_backend() {
        // Distinct query, key, and value inputs make a mix-up between their cotangents visible.
        let client = execution_client();
        let session = Session::builder().client(client).build().unwrap();
        let mesh = domain_mesh(client, "x", 1);
        let query_values = [0.25f32, -0.5, 0.75, 1.0];
        let key_values = [-0.75f32, 0.5, 1.25, -0.25];
        let value_values = [1.5f32, -1.0, 0.5, 2.0];
        let device = |values: &[f32]| {
            replicated_array(&session, &mesh, DataType::F32, &[1, 2, 1, 2], values_to_bytes(values).as_slice())
        };
        let reference = |values: &[f32]| {
            CoreArray::from_elements(ArrayType::new_static(DataType::F32, [1, 2, 1, 2]), values).unwrap()
        };
        let configuration = AttentionConfiguration::new().with_scale(0.5).with_causal(true);

        let function = differentiable_dot_product_attention::<ArrayContext>(configuration);
        let inputs = AttentionInputs::new(device(&query_values), device(&key_values), device(&value_values));
        let context = inputs.query.domain();
        let (loss, gradients) = context
            .differentiate_at(inputs)
            .value_and_gradient(|inputs| {
                function.call(inputs).unwrap().reduce(&[0, 1, 2, 3], ReductionKind::Sum).unwrap()
            })
            .unwrap();

        let reference_function = differentiable_dot_product_attention::<ReferenceContext>(configuration);
        let (reference_loss, reference_gradients) = ReferenceContext::new()
            .differentiate_at(AttentionInputs::new(
                reference(&query_values),
                reference(&key_values),
                reference(&value_values),
            ))
            .value_and_gradient(|inputs| {
                reference_function.call(inputs).unwrap().reduce(&[0, 1, 2, 3], ReductionKind::Sum).unwrap()
            })
            .unwrap();

        assert_matches_reference(&loss, &reference_loss);
        assert_matches_reference(&gradients.query, &reference_gradients.query);
        assert_matches_reference(&gradients.key, &reference_gradients.key);
        assert_matches_reference(&gradients.value, &reference_gradients.value);
    }

    #[test]
    fn test_portable_attention_backward_with_placed_inputs_matches_reference_backend() {
        // The inputs are placed differently over two devices, so the portable bodies reshard the scores to the
        // placement of the bias, replicate a cotangent along a contracted dimension that its other input shards, and
        // return each gradient with the sharding of its input. None of this changes the elements, which are those of
        // the reference backend over inputs without a sharding. A key that is sharded along its sequence shards the
        // scores along the dimension over which the softmax reduces its maximum.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let mesh = DeviceMesh::new(logical_mesh.clone(), domain_mesh(client, "x", 2).devices().to_vec()).unwrap();
        let values = |start: f32, count: usize| (0..count).map(|index| start + 0.25 * index as f32).collect::<Vec<_>>();
        let placed = |dimensions: &[usize], axis: Option<usize>, start: f32| {
            let mut placements = vec![ShardingDimension::Replicated; dimensions.len()];
            if let Some(axis) = axis {
                placements[axis] = ShardingDimension::sharded(["x"]);
            }
            let r#type = ArrayType::new_static(DataType::F32, dimensions.to_vec())
                .with_sharding(Sharding::new(logical_mesh.clone(), placements).unwrap())
                .unwrap();
            let bytes = values_to_bytes(values(start, dimensions.iter().product()).as_slice());
            Array::from_host_buffer(&session, r#type, mesh.clone(), None, bytes).unwrap()
        };
        let reference = |dimensions: &[usize], start: f32| {
            CoreArray::from_elements(
                ArrayType::new_static(DataType::F32, dimensions.to_vec()),
                values(start, dimensions.iter().product()).as_slice(),
            )
            .unwrap()
        };

        let reference_function =
            differentiable_dot_product_attention::<ReferenceContext>(AttentionConfiguration::new());
        let (reference_loss, reference_gradients) = ReferenceContext::new()
            .differentiate_at(AttentionInputs {
                bias: Some(reference(&[2, 1, 2, 2], -0.5)),
                ..AttentionInputs::new(
                    reference(&[2, 2, 1, 2], -1.0),
                    reference(&[2, 2, 1, 2], 0.5),
                    reference(&[2, 2, 1, 2], -2.0),
                )
            })
            .value_and_gradient(|inputs| {
                let output = reference_function.call(inputs).unwrap();
                output.mul(&output).unwrap().reduce(&[0, 1, 2, 3], ReductionKind::Sum).unwrap()
            })
            .unwrap();

        let function = differentiable_dot_product_attention::<ArrayContext>(AttentionConfiguration::new());
        for (query_axis, key_axis, value_axis, bias_axis) in [
            (None, None, None, None),
            (Some(1), None, None, None),
            (None, Some(0), None, None),
            (None, Some(1), None, None),
            (None, None, Some(3), None),
            (None, None, None, Some(0)),
            (None, None, None, Some(2)),
            (None, None, None, Some(3)),
            (Some(0), Some(0), Some(0), Some(0)),
        ] {
            let inputs = AttentionInputs {
                bias: Some(placed(&[2, 1, 2, 2], bias_axis, -0.5)),
                ..AttentionInputs::new(
                    placed(&[2, 2, 1, 2], query_axis, -1.0),
                    placed(&[2, 2, 1, 2], key_axis, 0.5),
                    placed(&[2, 2, 1, 2], value_axis, -2.0),
                )
            };
            let input_types = [&inputs.query, &inputs.key, &inputs.value, inputs.bias.as_ref().unwrap()]
                .map(|input| input.r#type().into_owned());
            let context = inputs.query.domain();
            let (loss, gradients) = context
                .differentiate_at(inputs)
                .value_and_gradient(|inputs| {
                    let output = function.call(inputs).unwrap();
                    output.mul(&output).unwrap().reduce(&[0, 1, 2, 3], ReductionKind::Sum).unwrap()
                })
                .unwrap();
            assert_matches_reference(&loss, &reference_loss);
            assert_matches_reference(&gradients.query, &reference_gradients.query);
            assert_matches_reference(&gradients.key, &reference_gradients.key);
            assert_matches_reference(&gradients.value, &reference_gradients.value);
            assert_matches_reference(gradients.bias.as_ref().unwrap(), reference_gradients.bias.as_ref().unwrap());
            let gradient_types = [&gradients.query, &gradients.key, &gradients.value, gradients.bias.as_ref().unwrap()]
                .map(|gradient| gradient.r#type().into_owned());
            assert_eq!(gradient_types, input_types);
        }
    }

    #[test]
    fn test_portable_attention_with_dynamic_extents() {
        // Portable attention obtains every logical extent from the mixed array IR, so bounded dynamic programs do not
        // need to expose physical padding as sequence length inputs and support the same grouped query and window
        // configurations as static programs. Explicit lengths remain an independent semantic mask when provided.
        let batch = DimensionVariable::new("batch", DimensionBounds::new(1, Some(4)).unwrap());
        let operand_type = |heads: usize| {
            ArrayType::new(
                DataType::BF16,
                Shape::new(vec![
                    Dimension::Dynamic(batch.clone()),
                    Dimension::Static(4),
                    Dimension::Static(heads),
                    Dimension::Static(8),
                ]),
            )
        };
        let lengths_type = ArrayType::new(DataType::I32, Shape::new(vec![Dimension::Dynamic(batch.clone())]));
        let boundary = |key_value_heads: usize, sequence_lengths: bool| {
            let mut input_types = vec![operand_type(2), operand_type(key_value_heads), operand_type(key_value_heads)];
            if sequence_lengths {
                input_types.extend([lengths_type.clone(), lengths_type.clone()]);
            }
            let input_structure = AttentionInputs {
                query_sequence_lengths: sequence_lengths.then_some(Placeholder),
                key_value_sequence_lengths: sequence_lengths.then_some(Placeholder),
                ..AttentionInputs::new(Placeholder, Placeholder, Placeholder)
            };
            (input_structure, input_types)
        };
        let configuration = AttentionConfiguration::new().with_scale(0.125);
        let windowed = configuration.with_causal(true).with_local_window((1, 0));
        for (key_value_heads, sequence_lengths, configuration) in
            [(2, false, configuration), (2, true, windowed), (1, true, configuration)]
        {
            let (input_structure, input_types) = boundary(key_value_heads, sequence_lengths);
            let program = forward_program(configuration, input_structure, false, input_types, 1);
            assert_eq!(program.2, vec![operand_type(2)]);
            lower(&program, None).unwrap();
        }

        // The analytical backward uses the same first-class dimensions and mask construction.
        for (sequence_lengths, configuration) in [(false, configuration), (true, windowed)] {
            let (input_structure, input_types) = boundary(2, sequence_lengths);
            lower(&training_program(configuration, input_structure, input_types), None).unwrap();
        }

        // Bounded dynamic fused attention requires sequence lengths, which mask the physical padding.
        let fused = configuration.with_implementation(AttentionImplementation::Fused);
        let (input_structure, input_types) = boundary(2, true);
        let module = lower(&forward_program(fused, input_structure, false, input_types, 1), Some("cuda")).unwrap();
        assert!(module.contains("stablehlo.custom_call @__cudnn$fmhaSoftmax("));
        assert!(module.contains("PADDING"));
        let (input_structure, input_types) = boundary(2, false);
        assert!(matches!(
            lower(&forward_program(fused, input_structure, false, input_types, 1), Some("cuda")),
            Err(Error::Lowering(LoweringError::UnsupportedOperation { reason, .. }))
                if reason
                    == "the fused attention implementation is unavailable because bounded-dynamic operands require query or key/value sequence \
                        lengths",
        ));
    }

    #[test]
    fn test_attention_jax_surface() {
        // Rank-3 attention, an arbitrary Boolean mask, one independently present sequence length input, an
        // asymmetric local window, default scaling, and a residual all lower through the portable body.
        let query_type = attention_array_type(DataType::F32, &[2, 1, 2]);
        let key_value_type = attention_array_type(DataType::F32, &[3, 1, 2]);
        let mask_type = attention_array_type(DataType::Boolean, &[1, 2, 3]);
        let lengths_type = attention_array_type(DataType::I32, &[1]);
        let input_structure = AttentionInputs {
            mask: Some(Placeholder),
            query_sequence_lengths: Some(Placeholder),
            ..AttentionInputs::new(Placeholder, Placeholder, Placeholder)
        };
        let configuration = AttentionConfiguration::new()
            .with_local_window(Some((2, 1)))
            .with_implementation(AttentionImplementation::Portable);
        let input_types = vec![query_type.clone(), key_value_type.clone(), key_value_type, mask_type, lengths_type];
        let program = forward_program(configuration, input_structure, true, input_types, 1);
        let module = lower(&program, None).unwrap();
        assert!(module.contains("stablehlo.and"));
        assert!(module.contains("stablehlo.exponential"));
        assert!(!module.contains("__cudnn$fmha"));
        assert_eq!(program.2, vec![query_type, attention_array_type(DataType::F32, &[2, 1])]);

        // The cuDNN adapter normalizes `TNH` inputs, turns an arbitrary Boolean mask into an additive bias, and
        // synthesizes the absent key/value length vector while preserving a supported causal left window. The
        // matching backward discards the cotangent of the synthetic mask bias and returns the three input cotangents.
        let query_type = attention_array_type(DataType::F16, &[4, 2, 8]);
        let key_value_type = attention_array_type(DataType::F16, &[4, 2, 8]);
        let input_types = vec![
            query_type.clone(),
            key_value_type.clone(),
            key_value_type.clone(),
            attention_array_type(DataType::Boolean, &[1, 4, 4]),
            attention_array_type(DataType::I32, &[1]),
        ];
        let configuration = AttentionConfiguration::new()
            .with_causal(true)
            .with_local_window((2, 0))
            .with_implementation(AttentionImplementation::Fused);
        let program = forward_program(configuration, input_structure, true, input_types.clone(), 1);
        let forward = lower(&program, Some("cuda")).unwrap();
        assert!(forward.contains("stablehlo.custom_call @__cudnn$fmhaScaleBiasSoftmax("));
        assert!(forward.contains("PADDING_CAUSAL"));
        assert!(forward.contains("stablehlo.select"));
        assert!(forward.contains("stablehlo.get_dimension_size %arg1, dim = 0"));
        assert!(forward.contains("tensor<4x2x8xf16>"));
        assert_eq!(program.2, vec![query_type.clone(), attention_array_type(DataType::F32, &[4, 2])]);

        let program = training_program(configuration, input_structure, input_types);
        let backward = lower(&program, Some("cuda")).unwrap();
        assert!(backward.contains("stablehlo.custom_call @__cudnn$fmhaScaleBiasSoftmaxBackward("));
        assert_eq!(program.2, vec![query_type.clone(), query_type, key_value_type.clone(), key_value_type]);
    }

    #[test]
    fn test_attention_jax_surface_matches_reference_backend() {
        // A broadcast rank-0 bias, an arbitrary mask, independent length vectors, the default scale, an asymmetric
        // window, and the residual all agree with the reference backend.
        let client = execution_client();
        let session = Session::builder().client(client).build().unwrap();
        let mesh = domain_mesh(client, "x", 1);
        let query_values = (0..12).map(|index| (index as f32 - 5.0) * 0.25).collect::<Vec<_>>();
        let key_values = (0..12).map(|index| ((index * 5 % 13) as f32 - 6.0) * 0.25).collect::<Vec<_>>();
        let value_values = (0..12).map(|index| ((index * 3 % 7) as f32 - 3.0) * 0.5).collect::<Vec<_>>();
        let operand_type = ArrayType::new_static(DataType::F32, [1, 3, 2, 2]);
        let reference_inputs = AttentionInputs {
            query: CoreArray::from_elements(operand_type.clone(), &query_values).unwrap(),
            key: CoreArray::from_elements(operand_type.clone(), &key_values).unwrap(),
            value: CoreArray::from_elements(operand_type, &value_values).unwrap(),
            bias: Some(CoreArray::from_elements(ArrayType::scalar(DataType::F32), &[0.25f32]).unwrap()),
            mask: Some(
                CoreArray::from_elements(
                    ArrayType::new_static(DataType::Boolean, [3, 3]),
                    &[true, false, false, true, true, false, true, true, true],
                )
                .unwrap(),
            ),
            query_sequence_lengths: Some(
                CoreArray::from_elements(ArrayType::new_static(DataType::I32, [1]), &[2i32]).unwrap(),
            ),
            key_value_sequence_lengths: Some(
                CoreArray::from_elements(ArrayType::new_static(DataType::I32, [1]), &[3i32]).unwrap(),
            ),
            dropout_state: None,
        };
        let device = |value: &CoreArray| {
            let r#type = value.r#type();
            let dimensions = r#type.static_shape().unwrap().dimensions().to_vec();
            replicated_array(&session, &mesh, r#type.data_type(), &dimensions, value.logical_bytes().as_slice())
        };
        let device_inputs = AttentionInputs {
            query: device(&reference_inputs.query),
            key: device(&reference_inputs.key),
            value: device(&reference_inputs.value),
            bias: reference_inputs.bias.as_ref().map(device),
            mask: reference_inputs.mask.as_ref().map(device),
            query_sequence_lengths: reference_inputs.query_sequence_lengths.as_ref().map(device),
            key_value_sequence_lengths: reference_inputs.key_value_sequence_lengths.as_ref().map(device),
            dropout_state: None,
        };
        let configuration = AttentionConfiguration::new().with_causal(true).with_local_window((2, 1));
        let (output, residual) =
            dot_product_attention::<ArrayContext>(configuration).call_with_residual(device_inputs).unwrap();
        let (reference_output, reference_residual) = dot_product_attention::<ReferenceContext>(configuration)
            .call_with_residual(reference_inputs)
            .unwrap();
        assert_matches_reference(&output, &reference_output);
        assert_matches_reference(&residual, &reference_residual);
    }
}
