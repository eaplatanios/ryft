//! Lowering of [`WhileOperation`] to [StableHLO `while`](https://openxla.org/stablehlo/spec#while).
//!
//! A while loop lowers only from the [`Type`] operation family, which stores its condition and body regions.
//! The homogeneous [`ArrayType`] payload carries no regions and is rejected. The loop state of the lowered
//! `stablehlo.while` is `[counter?, states..., predicate?, tokens...]`, which holds an `i64` iteration counter when the
//! loop has an iteration bound, the loop states, the carried predicate when the loop threads its predicate through its
//! state, and one token per ordered effect class that either region uses. The predicate is threaded for a batched
//! (i.e., non-scalar) predicate, which lowers with masked state updates, for an effectful condition, whose effects a
//! `stablehlo.while` condition region cannot thread, and for a bounded loop, whose condition must not run once the
//! bound is reached. A threaded predicate is evaluated once before the loop and once after each body run, while the
//! pure condition of an unbounded loop with a scalar predicate is evaluated in the condition region directly. An entry
//! guard checks the input relationships that the actual input types leave unproven before the loop, the outputs are
//! normalized to the refined output types of the loop, and outputs whose types place them over explicit mesh axes
//! are constrained to that placement. Reference state is discharged before lowering.

use ryft_core::macros::check_count;
use ryft_core::{
    ArrayType, ComparisonDirection, DataType, EffectClasses, Operation, ProgramError, ReductionKind, TypedProgram,
    WhileOperation,
};
use ryft_mlir::dialects::{stable_hlo, tensor};
use ryft_mlir::{Block, Operation as MlirOperation, Region, Type as MlirType, Value as MlirValue, ValueRef};

use crate::lowering::effects::{EffectClassesExtension, EffectTokens};
use crate::lowering::programs::ProgramInlineLoweringExtension;
use crate::lowering::types::lower_to_dynamic_shape;
use crate::operations::comparisons::ComparisonDirectionLoweringExtension;
use crate::operations::control_flow::{
    append_loop_effect_tokens, lower_control_flow_region, lower_explicit_sharding_constraints,
    lower_refined_region_outputs, lower_region_guard, lowered_effect_classes, set_threaded_effect_tokens,
    threaded_effect_token_values, validate_unthreaded_effect_tokens,
};
use crate::operations::reductions::ReductionKindLoweringExtension;
use crate::{
    ArrayTypeExtension, ArrayTypeLoweringExtension, Error, LowerableOperation, LoweringContext, PhysicalStoragePadding,
    ProgramLoweringOperation, Type, TypeLoweringExtension, ValueRefExtension, lower_i64_vector, lower_index_constant,
};

impl LowerableOperation for WhileOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        // Array dispatch calls this rule if the operation bypasses promotion to its backend variant.
        let _ = (context, input_values, input_types, output_types);
        Err(ProgramError::UnsupportedOperation {
            message: format!(
                "higher-order operation `{}` must be stored directly in the enclosing backend operation family",
                self.name(),
            ),
        }
        .into())
    }
}

impl LowerableOperation for WhileOperation<Type> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[Type],
        output_types: &[Type],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        // A while loop lowers to one `stablehlo.while` whose state starts with the loop inputs, which the condition and
        // the body receive as their shared state types. The lowering proceeds in order:
        //
        //   1. An entry guard checks the input relationships that the actual input types leave unproven, and each input
        //      is then converted from its actual type to its state type.
        //   2. A threaded predicate is evaluated once on the entry state, and the tokens of the threaded effect classes
        //      enter the loop state after it.
        //   3. The condition region reads a threaded predicate, which it reduces when the predicate is batched, or
        //      evaluates a pure condition, and conjoins the iteration bound. The body region runs the body, masks the
        //      state updates of a batched predicate, and re-evaluates a threaded predicate unless the bound is reached.
        //   4. The trailing token results become the current tokens of the enclosing scope, the state results are
        //      normalized to the refined `output_types` of the loop, and each result whose type places it over an
        //      explicit mesh axis is constrained to that placement.
        //
        // The program that attaches the loop validated its regions, their signatures, and its input count, so a
        // mismatch here is an internal error, reported as the operation's own region contract and input count would
        // report it.
        context.validate_pending_reductions_across_regions(self.name(), input_types, output_types)?;
        self.validate_region_count(context.regions().len())?;

        let (mlir_context, location) = (context.mlir_context(), context.location());
        let block = &mut context.block();
        let regions = context.replace_regions(Vec::new());
        let (condition, body) = (&regions[0], &regions[1]);
        let state_types = body.input_types();
        let state_count = state_types.len();
        check_count!("input", input_values, state_count, ProgramError);
        check_count!("input", input_types, state_count, ProgramError);
        check_count!("output", body.output_types(), state_count, ProgramError);

        let condition_output_types = condition.output_types();
        check_count!("output", condition_output_types, 1, ProgramError);

        // The condition and the body share the loop state's declared types. Guarding the initial entry before the loop
        // checks what eager entry validation checks, because later iterations enter with the body's own typed outputs.
        lower_region_guard(
            self.name(),
            &state_types,
            input_types,
            input_values,
            context.effect_tokens_mut(),
            block,
            mlir_context,
            location,
        )?;

        // Inputs only need to refine the state types, so each one is converted to the lowered type of its state first.
        let input_values = input_values
            .iter()
            .zip(input_types)
            .zip(state_types.iter())
            .map(|((value, input_type), state_type)| {
                lower_to_dynamic_shape(*value, input_type, state_type, block, mlir_context, location)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let input_values = input_values.as_slice();

        // A batched (i.e., non-scalar) predicate lowers with the masked semantics owned by this primitive, mirroring
        // JAX's `_while_lowering`. Rather than re-evaluating the condition in both regions, the predicate of each batch
        // item is threaded through the loop state as one extra carried value, as in JAX's `(pred, ..., carry)` layout.
        // The condition region only reduces the carried predicate with a Boolean `or` into the scalar continuation
        // decision, and the body region selects per state element between the body's candidate update and the carried
        // predicate of the incoming state, then recomputes the predicate on the updated state for the next iteration.
        // The condition is therefore evaluated exactly once per iteration, plus once before the loop to seed the
        // initial predicate, and never twice. A loop with a batched predicate is always pure, because the while
        // signature validation rejects its effects, which cannot be masked for finished batch items. The only
        // tokens that such a loop threads are those of the assertions that lowering synthesizes.
        let predicate_type = <&ArrayType>::try_from(&condition_output_types[0]).map_err(ProgramError::from)?.clone();
        let batched_predicate = predicate_type.rank() > 0;

        // The condition region of a StableHLO `while` can return only the continuation predicate, not updated effect
        // tokens. Therefore, an effectful scalar condition is evaluated before the loop and after each body execution,
        // with its predicate carried through the loop state. This runs the condition effects exactly once per
        // evaluation and lets the body return their updated tokens. Batched predicates already carry their predicate
        // the same way for masking.
        let condition_effects = lowered_effect_classes(condition)?;
        let iteration_bound = self.iteration_bound();

        // Bounded loops also thread pure predicates so reaching the bound skips the condition computation entirely,
        // including any nested pure loop that would otherwise diverge on the final state.
        let threaded_predicate = batched_predicate || !condition_effects.is_empty() || iteration_bound.is_some();
        let predicate_dimensions = (0..predicate_type.rank()).collect::<Vec<_>>();
        let predicate_offset = if threaded_predicate { 1 } else { 0 };

        // A semantic iteration bound is enforced by threading an internal `i64` iteration counter through the
        // `stablehlo.while` state as element 0, which starts at zero and is incremented once per body run, and by
        // conjoining `counter < bound` into the lowered condition. The counter is internal extra state, so the
        // operation's outputs remain exactly the original state elements. Unbounded loops emit no counter
        // machinery at all.
        let counter_offset = if iteration_bound.is_some() { 1 } else { 0 };

        // Carry one trailing token for each ordered class used by either nested program. Each class advances
        // independently through the body, and a body that is pure for one active class returns that class's entry
        // token unchanged.
        let threaded_effects = condition_effects.union(lowered_effect_classes(body)?);

        // The loop state is laid out as `[counter?, states..., predicate?, tokens...]`, with one token per threaded
        // ordered effect class.
        let predicate_index = counter_offset + state_count;
        let token_start_index = counter_offset + state_count + predicate_offset;
        let mut full_state_types = Vec::with_capacity(counter_offset + state_count + predicate_offset);
        if iteration_bound.is_some() {
            full_state_types.push(ArrayType::scalar(DataType::I64).into());
        }
        full_state_types.extend(state_types.iter().cloned());
        if threaded_predicate {
            full_state_types.push(predicate_type.clone().into());
        }
        let mut lowered_state_types = full_state_types
            .iter()
            .map(|r#type| r#type.lower(mlir_context, location).map(|tensor_type| tensor_type.as_ref()))
            .collect::<Result<Vec<_>, _>>()?;

        // Seed the loop state. A threaded predicate is evaluated once on the entry state in the enclosing block. For an
        // effectful scalar condition, this also advances its ordered effect chains before those tokens enter the loop.
        let mut state_values = Vec::with_capacity(token_start_index);
        if iteration_bound.is_some() {
            state_values.push(lower_index_constant(0, block, location)?);
        }
        state_values.extend_from_slice(input_values);
        if threaded_predicate {
            let initial_predicate = condition.lower_inline(context, input_values)?;
            state_values.push(initial_predicate[0]);
        }
        append_loop_effect_tokens(
            threaded_effects,
            context.effect_tokens_mut(),
            &mut state_values,
            &mut lowered_state_types,
            block,
            mlir_context,
            location,
        )?;
        let block_arguments = lowered_state_types.iter().map(|r#type| (*r#type, location)).collect::<Vec<_>>();
        let token_count = threaded_effects.threaded_token_classes().count();

        let mut condition_region = mlir_context.region();
        let condition_block = mlir_context.block(block_arguments.as_slice());
        let mut condition_block_ref = condition_block.as_ref();

        // A threaded predicate is read from the loop state. Batched predicates are reduced with Boolean `or`, so
        // the loop continues while any batch item remains active. Effectful scalar predicates are already scalar.
        // Pure unbounded scalar predicates retain the smaller representation and are evaluated directly in this
        // region.
        let loop_predicate = if threaded_predicate {
            let carried_predicate = condition_block_ref.argument(predicate_index)?.as_ref();
            if batched_predicate {
                ReductionKind::Any.lower(
                    predicate_dimensions.as_slice(),
                    carried_predicate,
                    &ArrayType::scalar(DataType::Boolean),
                    None,
                    &mut condition_block_ref,
                    mlir_context,
                    location,
                )?
            } else {
                carried_predicate
            }
        } else {
            let condition_inputs = (counter_offset..counter_offset + state_count)
                .map(|index| Ok(condition_block_ref.argument(index)?.as_ref()))
                .collect::<Result<Vec<_>, Error>>()?;
            let tokens = (token_start_index..token_start_index + token_count)
                .map(|index| Ok(condition_block_ref.argument(index)?.as_ref()))
                .collect::<Result<Vec<_>, Error>>()?;
            let mut condition_effect_tokens = EffectTokens::default();
            set_threaded_effect_tokens(&mut condition_effect_tokens, threaded_effects, |offset| tokens[offset]);
            let entry_effect_tokens = condition_effect_tokens;
            let mut condition_context =
                context.with_block(condition_block_ref).with_effect_tokens(condition_effect_tokens);
            let condition_outputs = condition.lower_inline(&mut condition_context, condition_inputs.as_slice())?;
            let condition_effect_tokens = *condition_context.effect_tokens();
            // The condition region of a `stablehlo.while` returns only the predicate, so it threads no token.
            validate_unthreaded_effect_tokens(entry_effect_tokens, condition_effect_tokens, EffectClasses::NONE)?;
            condition_outputs[0]
        };

        let predicate = match iteration_bound {
            Some(bound) => {
                let counter = condition_block_ref.argument(0)?.as_ref();
                let bound_constant = lower_index_constant(bound, &mut condition_block_ref, location)?;
                let counter_predicate = ComparisonDirection::LessThan.lower_comparison(
                    counter,
                    bound_constant,
                    &mut condition_block_ref,
                    location,
                )?;
                let fused = condition_block_ref.append_operation(stable_hlo::and(
                    loop_predicate,
                    counter_predicate,
                    location,
                )?)?;
                fused.result(0)?.as_ref()
            }
            None => loop_predicate,
        };

        condition_block_ref.append_operation(stable_hlo::r#return(&[predicate], location)?)?;
        condition_region.append_block(condition_block)?;

        let mut body_region = mlir_context.region();
        let body_block = mlir_context.block(block_arguments.as_slice());
        let mut body_block_ref = body_block.as_ref();
        let body_inputs = (counter_offset..counter_offset + state_count)
            .map(|index| Ok(body_block_ref.argument(index)?.as_ref()))
            .collect::<Result<Vec<_>, Error>>()?;
        let tokens = (token_start_index..token_start_index + token_count)
            .map(|index| Ok(body_block_ref.argument(index)?.as_ref()))
            .collect::<Result<Vec<_>, Error>>()?;
        let mut body_effect_tokens = EffectTokens::default();
        set_threaded_effect_tokens(&mut body_effect_tokens, threaded_effects, |offset| tokens[offset]);
        let entry_effect_tokens = body_effect_tokens;
        let mut body_context = context.with_block(body_block_ref).with_effect_tokens(body_effect_tokens);
        let body_outputs = body.lower_inline(&mut body_context, body_inputs.as_slice())?;
        body_effect_tokens = *body_context.effect_tokens();

        // For a batched predicate, mask each carry update under the carried predicate of the incoming state,
        // so finished batch items freeze. A scalar loop uses the body outputs directly.
        let next_state_values = if batched_predicate {
            let carried_predicate = body_block_ref.argument(predicate_index)?.as_ref();
            body_outputs
                .into_iter()
                .zip(body_inputs.iter())
                .zip(state_types.iter())
                .map(|((candidate, carried), state_type)| {
                    // A first-class dimension carry is loop invariant under a batched predicate, which is the contract
                    // that `WhileType` documents, so masking it is the identity and the body's candidate output is
                    // threaded on directly. This matches eager interpretation, whose `select` returns equal dimension
                    // carries unchanged.
                    if matches!(state_type, Type::Dimension(_)) {
                        return Ok(candidate);
                    }

                    let state_type = <&ArrayType>::try_from(state_type).map_err(ProgramError::from)?;

                    // The predicate broadcasts to each state element's shape along its leading axes, and a state
                    // element already shaped like the predicate reuses it directly.
                    let element_mask = if state_type.shape() == predicate_type.shape() {
                        carried_predicate
                    } else {
                        let mask_type = ArrayType::new(DataType::Boolean, state_type.shape().clone());
                        if state_type.static_shape().is_some() {
                            let broadcast = body_block_ref.append_operation(stable_hlo::broadcast(
                                carried_predicate,
                                mask_type.lower(mlir_context, location)?,
                                predicate_dimensions.as_slice(),
                                location,
                            )?)?;
                            broadcast.result(0)?.as_ref()
                        } else if let Ok(physical_type) = mask_type.physical_bound_type() {
                            // Broadcast bounded storage, then restore every logical extent from the carry. A predicate
                            // cannot supply the dynamic sizes of trailing state axes, and native bounded broadcast
                            // results admit at most one dynamic axis.
                            let predicate = predicate_type.lower_padded_physical_storage(
                                carried_predicate,
                                PhysicalStoragePadding::Constant(0.0),
                                &mut body_block_ref,
                                mlir_context,
                                location,
                            )?;
                            let broadcast = body_block_ref.append_operation(stable_hlo::broadcast(
                                predicate,
                                physical_type.lower(mlir_context, location)?,
                                predicate_dimensions.as_slice(),
                                location,
                            )?)?;
                            let sources = (0..state_type.rank()).map(|axis| (*carried, axis)).collect::<Vec<_>>();
                            mask_type.restore_dynamic_dimensions(
                                broadcast.result(0)?.as_ref(),
                                &sources,
                                &mut body_block_ref,
                                mlir_context,
                                location,
                            )?
                        } else {
                            let extents = (0..state_type.rank())
                                .map(|axis| carried.widen_dimension_to_i64(axis, &mut body_block_ref, location))
                                .collect::<Result<Vec<_>, _>>()?;
                            let shape = lower_i64_vector(&extents, &mut body_block_ref, location)?;
                            let broadcast = body_block_ref.append_operation(stable_hlo::dynamic_broadcast(
                                carried_predicate,
                                shape,
                                predicate_dimensions.as_slice(),
                                None,
                                None,
                                location,
                            )?)?;
                            let result = broadcast.result(0)?.as_ref();
                            let expected_type = mask_type.lower(mlir_context, location)?;
                            if result.r#type()? == expected_type.as_ref() {
                                result
                            } else {
                                body_block_ref
                                    .append_operation(tensor::cast(result, expected_type, location)?)?
                                    .result(0)?
                                    .as_ref()
                            }
                        }
                    };

                    let select = body_block_ref.append_operation(stable_hlo::select(
                        element_mask,
                        candidate,
                        *carried,
                        location,
                    )?)?;

                    Ok(select.result(0)?.as_ref())
                })
                .collect::<Result<Vec<_>, Error>>()?
        } else {
            body_outputs
        };

        let next_counter = if iteration_bound.is_some() {
            let counter = body_block_ref.argument(0)?.as_ref();
            let one = lower_index_constant(1, &mut body_block_ref, location)?;
            let next_counter = body_block_ref.append_operation(stable_hlo::add(counter, one, location)?)?;
            Some(next_counter.result(0)?.as_ref())
        } else {
            None
        };

        // Recompute a threaded predicate after the body. At the semantic bound, the condition must not run again,
        // because eager interpretation checks the bound before evaluating it. An extra evaluation could cause
        // observable effects or diverge even when the condition is pure. The guarded branch returns the predicate and
        // every active token, forwarding the incoming tokens unchanged when the bound is reached. The carried predicate
        // is immaterial then because the counter ends the loop.
        let next_predicate = if threaded_predicate {
            if let (Some(bound), Some(next_counter)) = (iteration_bound, next_counter) {
                let bound_constant = lower_index_constant(bound, &mut body_block_ref, location)?;
                let evaluate_condition = ComparisonDirection::LessThan.lower_comparison(
                    next_counter,
                    bound_constant,
                    &mut body_block_ref,
                    location,
                )?;
                let condition_region = lower_control_flow_region(
                    condition,
                    &body_context,
                    next_state_values.as_slice(),
                    &condition_output_types,
                    body_effect_tokens,
                    threaded_effects,
                )?;
                let mut finished_region = mlir_context.region();
                let finished_block = mlir_context.block_with_no_arguments();
                let mut finished_outputs = vec![body_block_ref.argument(predicate_index)?.as_ref()];
                finished_outputs.extend(threaded_effect_token_values(body_effect_tokens, threaded_effects));
                finished_block
                    .as_ref()
                    .append_operation(stable_hlo::r#return(finished_outputs.as_slice(), location)?)?;
                finished_region.append_block(finished_block)?;
                let guarded_condition = body_block_ref.append_operation(stable_hlo::r#if(
                    evaluate_condition,
                    condition_region,
                    finished_region,
                    location,
                )?)?;
                let tokens = (1..1 + token_count)
                    .map(|index| Ok(guarded_condition.result(index)?.as_ref()))
                    .collect::<Result<Vec<_>, Error>>()?;
                set_threaded_effect_tokens(&mut body_effect_tokens, threaded_effects, |offset| tokens[offset]);
                Some(guarded_condition.result(0)?.as_ref())
            } else {
                *body_context.effect_tokens_mut() = body_effect_tokens;
                let next_predicate = condition.lower_inline(&mut body_context, next_state_values.as_slice())?;
                body_effect_tokens = *body_context.effect_tokens();
                Some(next_predicate[0])
            }
        } else {
            None
        };

        validate_unthreaded_effect_tokens(entry_effect_tokens, body_effect_tokens, threaded_effects)?;

        let mut next_state = Vec::with_capacity(lowered_state_types.len());
        next_state.extend(next_counter);
        next_state.extend(next_state_values);
        next_state.extend(next_predicate);
        next_state.extend(threaded_effect_token_values(body_effect_tokens, threaded_effects));
        body_block_ref.append_operation(stable_hlo::r#return(next_state.as_slice(), location)?)?;
        body_region.append_block(body_block)?;

        let operation = block.append_operation(stable_hlo::r#while(
            state_values.as_slice(),
            condition_region,
            body_region,
            location,
        )?)?;

        let tokens = (token_start_index..token_start_index + token_count)
            .map(|index| Ok(operation.result(index)?.as_ref()))
            .collect::<Result<Vec<_>, Error>>()?;

        set_threaded_effect_tokens(context.effect_tokens_mut(), threaded_effects, |offset| tokens[offset]);

        let results = (counter_offset..counter_offset + state_count)
            .map(|index| Ok(operation.result(index)?.as_ref()))
            .collect::<Result<Vec<_>, Error>>()?;
        let results = lower_refined_region_outputs(results, &state_types, output_types, block, mlir_context, location)?;
        lower_explicit_sharding_constraints(context, results, output_types, block, location)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::OnceLock;

    use indoc::{formatdoc, indoc};
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Add, AddOperation, ArgMax, Array as CoreArray, ArrayOperation, AssertOperation, BatchAxis, Broadcast, Compare,
        CompareOperation, ComparisonDirection, CompilationTracer, ConstantOperation, Context, CustomCall,
        CustomCallOperation, Dimension, DimensionBounds, DimensionSizeOperation, DimensionType, DimensionVariable, Div,
        DomainTracingContext, Dot, DotDimensionNumbers, DynamicBroadcastOperation, DynamicSlice, DynamicUpdateSlice,
        EagerContext, Error as CoreError, Exp, Fill, FlatProgram, Iota, Logistic, MeshAxisType, Mul, NegOperation,
        OneLike, OneLikeOperation, OneOperation, Placeholder, PrintOperation, ProgramBuilder, ProjectedValue, Random,
        RandomState, Reduce, Reshape, Select, Shape, Sharding, ShardingDimension, Sub, SubOperation, Tanh, TopK, Typed,
        Value as CoreValue, ValueProjection, WhileOptions, ZeroLike, batch, r#while,
    };
    use ryft_mlir::{Context as MlirContext, Location};
    use ryft_pjrt::Client;
    use ryft_pjrt::extensions::ffi::{
        FfiBufferType, FfiCallFrame, FfiError, FfiExecutionStage, FfiHandler, FfiHandlerTraits, FfiInput, FfiOutput,
        FfiTypeId, XLA_FFI_CallFrame, XLA_FFI_Error, XLA_FFI_Handler,
    };

    use crate::lowering::contexts::ProgramLoweringContext;
    use crate::lowering::tests::{
        MixedValue, dynamic_dimension, execute_mixed_program, identity_branch, unproject_plain_program,
    };
    use crate::operations::Operation;
    use crate::operations::control_flow::tests::{
        compare, execute_on_two_devices, lowered_mixed_module, positive, two_device_mesh,
    };
    use crate::operations::debugging::{PrintCapture, ensure_print_handler_is_registered};
    use crate::sessions::tests::{domain_mesh, f32_scalar, program_array, read_first_shard, replicated_scalar_type};
    use crate::tests::{cpu_client, execution_client, replicated_array, values_to_bytes};
    use crate::{
        Array, ArrayCompilationTracer, CompilationOptions, CompiledFunction, Constant, LoweringOptions,
        ProgramLoweringExtension, Session, Value, compile,
    };

    use super::*;

    /// Shape and sampling hyperparameters of the tiny decode loop demo model.
    #[derive(Copy, Clone)]
    struct DecodeConfiguration {
        /// Vocabulary size (i.e., the number of token embeddings and output logits).
        vocabulary: usize,

        /// Model dimension shared by the embeddings, the attention cache rows, and the gated MLP.
        dimension: usize,

        /// Number of decode steps performed by the loop, which is also the capacity of the key and value caches.
        steps: usize,

        /// Number of logits with the highest probabilities that [`DecodeSampling::TopK`] sampling retains.
        top_k: usize,
    }

    /// Token selection strategy of one decode step.
    #[derive(Copy, Clone, PartialEq)]
    enum DecodeSampling {
        /// Deterministically selects the logit with the highest score.
        Greedy,

        /// Restricts the logits to their top-k entries and draws one categorically using the threaded ThreeFry
        /// generator state.
        TopK,
    }

    /// Attention implementation used by one decode step.
    #[derive(Copy, Clone, PartialEq)]
    enum DecodeAttention {
        /// Masked scaled dot-product attention composed from `ryft` operations.
        Composed,

        /// A registered [`DECODE_ATTENTION_CUSTOM_CALL_TARGET`] XLA FFI kernel computing the same attention.
        CustomCall,
    }

    /// Returns `count` deterministic pseudo-random weight values in `[-0.5, 0.5)` derived from `seed` with an
    /// xorshift generator, so the demo model is reproducible without carrying literal weight tables in the test.
    fn decode_weight_values(seed: u32, count: usize) -> Vec<f32> {
        let mut state = seed | 1;
        (0..count)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                ((state >> 8) as f32 / (1u32 << 24) as f32) - 0.5
            })
            .collect()
    }

    /// One decode step of the tiny language model with gated attention that the compiled decode loop demo and its
    /// eager reference loop share. The step is written once against the value capability traits of `ryft`, so the
    /// same function executes eagerly over reference [`CoreArray`](ryft_core::Array)s and stages symbolically over
    /// [`ArrayCompilationTracer`]s inside the compiled `While` body.
    ///
    /// The decode state is a vector of thirteen values. It holds the current position and token as `i32` scalars,
    /// the `[steps, dimension]` key and value caches, the `[steps]` record of decoded tokens, the `ui64[2]` ThreeFry
    /// generator state, and the seven weight matrices that stay invariant across the loop (i.e., the embeddings, the
    /// query, key, and value projections, the hidden and gate MLP projections, and the output projection). One step
    /// embeds the current token, appends its projected key and value rows to the caches at `position`, attends over
    /// the visible cache prefix, applies the MLP gated by `tanh` and `logistic` and the output projection, selects
    /// the next token according to `sampling`, records it, and advances the position.
    fn decode_step<C, V>(
        context: &C,
        state: &[V],
        configuration: &DecodeConfiguration,
        sampling: DecodeSampling,
        attention: DecodeAttention,
    ) -> Result<Vec<V>, ProgramError>
    where
        V: Clone
            + CoreValue<Type = ArrayType>
            + Add
            + Sub
            + Mul
            + Div
            + Exp
            + Tanh
            + Logistic
            + Dot
            + Reduce
            + Compare<V>
            + Select
            + TopK
            + ArgMax
            + DynamicSlice
            + DynamicUpdateSlice
            + Reshape
            + Broadcast
            + Random
            + CustomCall
            + OneLike
            + ZeroLike,
        C: Fill<f32, V> + Fill<i32, V> + Iota<V>,
    {
        let dimension = configuration.dimension;
        let position = state[0].clone();
        let token = state[1].clone();
        let tokens = state[4].clone();
        let generator = RandomState::new(state[5].clone());
        let embeddings = &state[6];
        let query_weights = &state[7];
        let key_weights = &state[8];
        let value_weights = &state[9];
        let hidden_weights = &state[10];
        let gate_weights = &state[11];
        let output_weights = &state[12];

        // Embed the current token and append its projected key and value rows to the caches at `position`.
        let zero_index = position.zero_like()?;
        let embedding =
            embeddings.dynamic_slice(&[token, zero_index.clone()], &[1, dimension])?.reshape([dimension])?;
        let vector_times_matrix = DotDimensionNumbers::new(vec![0], vec![0], Vec::new(), Vec::new());
        let query = embedding.dot(query_weights, &vector_times_matrix)?;
        let key = embedding.dot(key_weights, &vector_times_matrix)?;
        let value = embedding.dot(value_weights, &vector_times_matrix)?;
        let cache_keys =
            state[2].dynamic_update_slice(&key.reshape([1, dimension])?, &[position.clone(), zero_index.clone()])?;
        let cache_values =
            state[3].dynamic_update_slice(&value.reshape([1, dimension])?, &[position.clone(), zero_index])?;

        // Masked scaled dot-product attention over the visible cache prefix `[0, position]`.
        let attended = match attention {
            DecodeAttention::Composed => {
                let scores = cache_keys
                    .dot(&query, &DotDimensionNumbers::new(vec![1], vec![0], Vec::new(), Vec::new()))
                    .unwrap();
                let scores_type = scores.r#type().into_owned();
                let scale = context.fill(&scores_type, 1.0 / (dimension as f32).sqrt())?;
                let scores = scores.mul(&scale)?;
                let positions_type = tokens.r#type().into_owned();
                let positions = context.iota(&positions_type, 0)?;
                let visible = positions
                    .compare(&position.broadcast(positions_type, &[])?, ComparisonDirection::LessThanOrEqual)?;
                let masked = visible.select(&scores, &context.fill(&scores_type, -1.0e30f32)?)?;
                let stabilized = masked
                    .sub(&masked.reduce(&[0], ReductionKind::Max).unwrap().broadcast(scores_type.clone(), &[])?)?;
                let exponentials = stabilized.exp()?;
                let weights = exponentials
                    .div(&exponentials.reduce(&[0], ReductionKind::Sum).unwrap().broadcast(scores_type, &[])?)?;
                weights
                    .dot(&cache_values, &DotDimensionNumbers::new(vec![0], vec![0], Vec::new(), Vec::new()))
                    .unwrap()
            }
            DecodeAttention::CustomCall => {
                let operation =
                    CustomCallOperation::new(DECODE_ATTENTION_CUSTOM_CALL_TARGET, vec![query.r#type().into_owned()]);
                let inputs = [cache_keys.clone(), cache_values.clone(), query, position.clone()];
                V::custom_call(&operation, &inputs)?.remove(0)
            }
        };

        // Gated multilayer perceptron, output projection, and selection of the next token.
        let hidden = attended.dot(hidden_weights, &vector_times_matrix).unwrap().tanh()?;
        let gate = attended.dot(gate_weights, &vector_times_matrix).unwrap().logistic()?;
        let logits = hidden.mul(&gate)?.dot(output_weights, &vector_times_matrix)?;
        let (generator, next_token) = match sampling {
            DecodeSampling::Greedy => (generator, logits.argmax(0)?),
            DecodeSampling::TopK => {
                let (top_logits, top_indices) = logits.top_k(configuration.top_k, 0)?;
                let (generator, choice) = generator.random_categorical(&top_logits, 0)?;
                let next_token = top_indices.dynamic_slice(&[choice], &[1])?.reshape(Shape::scalar())?;
                (generator, next_token)
            }
        };
        let tokens = tokens.dynamic_update_slice(&next_token.reshape([1])?, std::slice::from_ref(&position))?;
        let position = position.add(&position.one_like()?)?;

        Ok(vec![
            position,
            next_token,
            cache_keys,
            cache_values,
            tokens,
            generator.into_value(),
            embeddings.clone(),
            query_weights.clone(),
            key_weights.clone(),
            value_weights.clone(),
            hidden_weights.clone(),
            gate_weights.clone(),
            output_weights.clone(),
        ])
    }

    /// Stages the decode loop demo as a `While` operation over the decode state of thirteen values. Both regions are
    /// traced with [`decode_step`] and a `position < steps` condition through the tracing frontend, and the staged
    /// loop returns the decoded tokens together with the final key and value caches.
    fn build_decode_loop(
        inputs: Vec<ArrayCompilationTracer>,
        configuration: &DecodeConfiguration,
        sampling: DecodeSampling,
        attention: DecodeAttention,
    ) -> Vec<ArrayCompilationTracer> {
        let context = inputs[0].value().context().clone();
        let carry_types = inputs.iter().map(|input| input.value().r#type().into_owned()).collect::<Vec<Type>>();
        let steps = configuration.steps;

        // The `While` condition and body region programs are staged in the XLA domain universe. Their tracers are
        // `CompilationTracer<Session>`s, whose `ArrayType` projections are `ArrayCompilationTracer`s, so the shared
        // `decode_step` model runs unchanged inside the staged regions and in the eager reference loop.
        let (_, condition) = DomainTracingContext::<Session, Value>::trace(
            |state: Vec<CompilationTracer<Session>>| {
                let state = state
                    .into_iter()
                    .map(|value| ValueProjection::<ArrayType>::into_projected(value).unwrap())
                    .collect::<Vec<_>>();
                let position = &state[0];
                let limit = position.domain().fill(&position.r#type(), steps as i32)?;
                Ok(vec![position.compare(&limit, ComparisonDirection::LessThan)?.into_value()])
            },
            carry_types.clone(),
        )
        .unwrap();
        let (_, body) = DomainTracingContext::<Session, Value>::trace(
            |state: Vec<CompilationTracer<Session>>| {
                let state = state
                    .into_iter()
                    .map(|value| ValueProjection::<ArrayType>::into_projected(value).unwrap())
                    .collect::<Vec<_>>();
                let context = state[0].domain();
                Ok(decode_step(&context, &state, configuration, sampling, attention)?
                    .into_iter()
                    .map(ProjectedValue::into_value)
                    .collect::<Vec<_>>())
            },
            carry_types,
        )
        .unwrap();
        let inputs = inputs.into_iter().map(ProjectedValue::into_value).collect::<Vec<_>>();
        let outputs = context
            .bind(Operation::While(WhileOperation::new()), vec![condition, body], inputs.as_slice())
            .unwrap();
        let outputs = outputs
            .into_iter()
            .map(|value| ValueProjection::<ArrayType>::into_projected(value).unwrap())
            .collect::<Vec<_>>();
        vec![outputs[4].clone(), outputs[2].clone(), outputs[3].clone()]
    }

    /// Runs the eager reference of the decode loop demo, which executes the same [`decode_step`] over reference
    /// [`CoreArray`](ryft_core::Array) values in a plain Rust loop, without `While` staging, compilation, or XLA.
    fn reference_decode_loop(
        initial_state: Vec<CoreArray>,
        configuration: &DecodeConfiguration,
        sampling: DecodeSampling,
    ) -> Vec<CoreArray> {
        let context = EagerContext::<CoreArray, ArrayOperation<CoreArray>>::new();
        let mut state = initial_state;
        for _ in 0..configuration.steps {
            state = decode_step(&context, &state, configuration, sampling, DecodeAttention::Composed).unwrap();
        }
        state
    }

    /// Name of the XLA custom call target registered by [`ensure_decode_attention_handler_registered`]. The target is
    /// a masked scaled dot-product attention kernel over `(keys [steps, dimension], values [steps, dimension],
    /// query [dimension], position i32[])` that produces the attended `[dimension]` vector, and it exercises a foreign
    /// FFI kernel inside a compiled decode loop.
    const DECODE_ATTENTION_CUSTOM_CALL_TARGET: &str = "ryft.test.decode_attention";

    /// Registers the [`DECODE_ATTENTION_CUSTOM_CALL_TARGET`] XLA FFI handler with the plugin backing the provided
    /// client. Registration is idempotent and global to the process, because the XLA runtime rejects registering the
    /// same target name again, so the outcome is cached in a [`OnceLock`].
    fn ensure_decode_attention_handler_registered(client: &Client<'_>) -> Result<(), ryft_pjrt::Error> {
        static DECODE_ATTENTION_HANDLER_REGISTRATION: OnceLock<Result<(), ryft_pjrt::Error>> = OnceLock::new();
        DECODE_ATTENTION_HANDLER_REGISTRATION
            .get_or_init(|| {
                let platform_name = client.platform_name()?.into_owned();
                client.register_ffi_handler(
                    DECODE_ATTENTION_CUSTOM_CALL_TARGET,
                    platform_name,
                    FfiHandler::from(decode_attention_handler as XLA_FFI_Handler),
                    FfiHandlerTraits::NONE,
                )
            })
            .clone()
    }

    /// XLA FFI handler for [`DECODE_ATTENTION_CUSTOM_CALL_TARGET`] custom calls. It computes masked scaled
    /// dot-product attention over the cache prefix `[0, position]`, matching the composed attention staged by
    /// [`decode_step`].
    unsafe extern "C" fn decode_attention_handler(call_frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
        // SAFETY: The XLA runtime passes a call frame that is valid for the duration of this invocation, and all
        // further unsafe access to it is localized in the safe `FfiCallFrame` wrapper and
        // `handle_decode_attention_call_frame`.
        unsafe {
            match FfiCallFrame::from_c_api(call_frame) {
                Err(_) => std::ptr::null_mut(),
                Ok(call_frame) if call_frame.register_metadata(FfiTypeId::default()) => std::ptr::null_mut(),
                Ok(call_frame) if call_frame.stage() != FfiExecutionStage::Execution => std::ptr::null_mut(),
                Ok(call_frame) => match call_frame.api() {
                    Err(_) => std::ptr::null_mut(),
                    Ok(api) => match handle_decode_attention_call_frame(&call_frame) {
                        Ok(()) => std::ptr::null_mut(),
                        Err(error) => error.to_c_api(api),
                    },
                },
            }
        }
    }

    /// Decodes a [`DECODE_ATTENTION_CUSTOM_CALL_TARGET`] call frame and fills its `[dimension]` output buffer with
    /// the masked scaled dot-product attention of the query over the `[0, position]` cache prefix, using the same
    /// `-1e30` mask value and the same softmax stabilized by the maximum as the composed attention in [`decode_step`].
    fn handle_decode_attention_call_frame(call_frame: &FfiCallFrame<'_>) -> Result<(), FfiError> {
        let mut inputs = call_frame.inputs();
        let mut next_buffer = |name: &str| match inputs.next() {
            Some(Ok(FfiInput::Buffer { buffer })) => Ok(buffer),
            _ => Err(FfiError::invalid_argument(format!(
                "expected the `{name}` input buffer of the `{DECODE_ATTENTION_CUSTOM_CALL_TARGET}` custom call"
            ))),
        };
        let keys = next_buffer("keys")?;
        let values = next_buffer("values")?;
        let query = next_buffer("query")?;
        let position = next_buffer("position")?;
        let mut outputs = call_frame.outputs();
        let Some(Ok(FfiOutput::Buffer { buffer: output })) = outputs.next() else {
            return Err(FfiError::invalid_argument(format!(
                "expected the `{DECODE_ATTENTION_CUSTOM_CALL_TARGET}` custom call to have one output buffer"
            )));
        };
        let &[steps, dimension] = keys.dimensions() else {
            return Err(FfiError::invalid_argument(format!(
                "expected the `keys` input of the `{DECODE_ATTENTION_CUSTOM_CALL_TARGET}` custom call to have rank 2"
            )));
        };
        if keys.element_type() != FfiBufferType::F32
            || values.element_type() != FfiBufferType::F32
            || query.element_type() != FfiBufferType::F32
            || position.element_type() != FfiBufferType::I32
            || values.dimensions() != [steps, dimension]
            || query.dimensions() != [dimension]
            || !position.dimensions().is_empty()
            || output.dimensions() != [dimension]
        {
            return Err(FfiError::invalid_argument(format!(
                "unexpected `{DECODE_ATTENTION_CUSTOM_CALL_TARGET}` custom call buffer types or shapes"
            )));
        }
        let steps = steps.max(0) as usize;
        let dimension = dimension.max(0) as usize;

        // SAFETY: All data pointers are provided by the XLA runtime, are valid for the duration of the handler
        // invocation, and, according to the element type and shape checks above, are backed by allocations of the
        // checked sizes. The runtime allocates inputs and outputs separately so they do not overlap.
        unsafe {
            let keys = std::slice::from_raw_parts(keys.data() as *const f32, steps * dimension);
            let values = std::slice::from_raw_parts(values.data() as *const f32, steps * dimension);
            let query = std::slice::from_raw_parts(query.data() as *const f32, dimension);
            let position = *(position.data() as *const i32);
            let output = std::slice::from_raw_parts_mut(output.data() as *mut f32, dimension);

            let scale = 1.0f32 / (dimension as f32).sqrt();
            let mut scores = vec![0.0f32; steps];
            for step in 0..steps {
                let row = &keys[step * dimension..(step + 1) * dimension];
                let score = row.iter().zip(query).map(|(key, query)| key * query).sum::<f32>() * scale;
                scores[step] = if step as i32 <= position { score } else { -1.0e30 };
            }

            let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exponentials: Vec<f32> = scores.iter().map(|score| (score - maximum).exp()).collect();
            let denominator: f32 = exponentials.iter().sum();
            output.fill(0.0);
            for step in 0..steps {
                let weight = exponentials[step] / denominator;
                let row = &values[step * dimension..(step + 1) * dimension];
                for (accumulator, value) in output.iter_mut().zip(row) {
                    *accumulator += weight * value;
                }
            }
        }

        Ok(())
    }

    /// Compiles the decode loop demo (i.e., a `While` loop with key and value caches, gated attention, greedy or top-k
    /// sampling, and an optional XLA FFI custom call) and executes it on the CPU plugin, runs the same model eagerly
    /// over the reference backend, and asserts that both decode the same tokens, because the ThreeFry draws are
    /// bit-exact across backends, and that their final key and value caches agree within floating-point tolerance.
    fn assert_decode_loop_matches_reference_backend(sampling: DecodeSampling, attention: DecodeAttention) {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        if attention == DecodeAttention::CustomCall {
            ensure_decode_attention_handler_registered(client).unwrap();
        }

        let configuration = DecodeConfiguration { vocabulary: 16, dimension: 8, steps: 6, top_k: 4 };
        let DecodeConfiguration { vocabulary, dimension, steps, .. } = configuration;
        let weight_dimensions: [&[usize]; 7] = [
            &[vocabulary, dimension],
            &[dimension, dimension],
            &[dimension, dimension],
            &[dimension, dimension],
            &[dimension, dimension],
            &[dimension, dimension],
            &[dimension, vocabulary],
        ];
        let weights: Vec<Vec<f32>> = weight_dimensions
            .iter()
            .enumerate()
            .map(|(index, dimensions)| decode_weight_values(index as u32 + 1, dimensions.iter().product()))
            .collect();

        let replicated = |data_type: DataType, dimensions: &[usize]| {
            ArrayType::new_static(data_type, dimensions)
                .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), dimensions.len()))
                .unwrap()
        };
        let mut input_types = vec![
            replicated(DataType::I32, &[]),
            replicated(DataType::I32, &[]),
            replicated(DataType::F32, &[steps, dimension]),
            replicated(DataType::F32, &[steps, dimension]),
            replicated(DataType::I32, &[steps]),
            replicated(DataType::U64, &[2]),
        ];
        input_types.extend(weight_dimensions.iter().map(|dimensions| replicated(DataType::F32, dimensions)));

        let compiled: CompiledFunction<Vec<ArrayType>, Vec<ArrayType>> = compile(
            |inputs| build_decode_loop(inputs, &configuration, sampling, attention),
            input_types.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();

        let device_input = |index: usize, bytes: Vec<u8>| {
            Array::from_host_buffer(&session, input_types[index].clone(), mesh.clone(), None, bytes.as_slice()).unwrap()
        };
        let mut device_inputs = vec![
            device_input(0, values_to_bytes::<i32>(&[0])),
            device_input(1, values_to_bytes::<i32>(&[3])),
            device_input(2, values_to_bytes::<f32>(&vec![0.0; steps * dimension])),
            device_input(3, values_to_bytes::<f32>(&vec![0.0; steps * dimension])),
            device_input(4, values_to_bytes::<i32>(&vec![0; steps])),
            device_input(5, values_to_bytes::<u64>(&[42, 0])),
        ];
        device_inputs
            .extend(weights.iter().enumerate().map(|(index, values)| device_input(index + 6, values_to_bytes(values))));
        let outputs = compiled.executable().execute(&session, device_inputs).unwrap();
        assert_eq!(outputs.len(), 3);
        let device_tokens = read_first_shard::<i32>(client, &outputs[0]);
        let device_cache_keys = read_first_shard::<f32>(client, &outputs[1]);
        let device_cache_values = read_first_shard::<f32>(client, &outputs[2]);

        let mut reference_state = vec![
            CoreArray::from_elements(ArrayType::new_static(DataType::I32, []), &[0i32]).unwrap(),
            CoreArray::from_elements(ArrayType::new_static(DataType::I32, []), &[3i32]).unwrap(),
            CoreArray::from_elements(
                ArrayType::new_static(DataType::F32, [steps, dimension]),
                &vec![0.0f32; steps * dimension],
            )
            .unwrap(),
            CoreArray::from_elements(
                ArrayType::new_static(DataType::F32, [steps, dimension]),
                &vec![0.0f32; steps * dimension],
            )
            .unwrap(),
            CoreArray::from_elements(ArrayType::new_static(DataType::I32, [steps]), &vec![0i32; steps]).unwrap(),
            CoreArray::from_elements(ArrayType::new_static(DataType::U64, [2]), &[42u64, 0]).unwrap(),
        ];
        reference_state.extend(weight_dimensions.iter().zip(&weights).map(|(dimensions, values)| {
            CoreArray::from_elements(ArrayType::new_static(DataType::F32, *dimensions), values).unwrap()
        }));
        let reference_state = reference_decode_loop(reference_state, &configuration, sampling);
        let reference_tokens = reference_state[4].elements::<i32>().unwrap();

        // The decoded token sequences must agree exactly, because greedy selection and the categorical draws over
        // bit-identical ThreeFry bits are only sensitive to floating-point differences at exact logit ties, which the
        // deterministic pseudo-random weights avoid.
        assert_eq!(device_tokens, reference_tokens);
        assert!(reference_tokens.iter().all(|&token| (0..vocabulary as i32).contains(&token)));

        // The decoded sequences are pinned. They are deterministic functions of the pseudo-random weights and the
        // ThreeFry seed, and pinning them guards against both backends drifting together. The greedy and sampled
        // sequences differ, demonstrating that the categorical draws actually steer decoding.
        let expected_tokens: &[i32] = match sampling {
            DecodeSampling::Greedy => &[12, 8, 12, 8, 12, 8],
            DecodeSampling::TopK => &[13, 12, 10, 10, 2, 15],
        };
        assert_eq!(device_tokens, expected_tokens);
        for (state_index, device_cache) in [(2, &device_cache_keys), (3, &device_cache_values)] {
            let reference_cache = reference_state[state_index].to_f64s();
            assert_eq!(device_cache.len(), reference_cache.len());
            for (index, (&device_value, &reference_value)) in
                device_cache.iter().zip(reference_cache.iter()).enumerate()
            {
                assert!(
                    (device_value as f64 - reference_value).abs() < 1e-4,
                    "cache element {index}: device {device_value} vs reference {reference_value}",
                );
            }
        }
    }

    #[test]
    fn test_while_operation_lower() -> Result<(), Error> {
        // An unbounded loop with a pure scalar condition evaluates its condition in the condition region and threads
        // only its states through the loop.
        let state_type = ArrayType::scalar(DataType::Boolean);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let condition_region = builder.import_program(unproject_plain_program(identity_branch(state_type.clone())));
        let body_region = builder.import_program(unproject_plain_program(identity_branch(state_type.clone())));
        let state = builder.add_input(state_type.clone().into());
        let output = builder.add_instruction(
            Operation::While(WhileOperation::new()),
            vec![condition_region, body_region],
            vec![state],
            None,
        )?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        let stablehlo = program.to_rendered_mlir("main", &LoweringOptions::new())?;
        assert_eq!(
            stablehlo,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<i1>) -> tensor<i1> {
                    %0 = stablehlo.while(%iterArg = %arg0) : tensor<i1>
                    cond {
                      stablehlo.return %iterArg : tensor<i1>
                    } do {
                      stablehlo.return %iterArg : tensor<i1>
                    }
                    return %0 : tensor<i1>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_while_operation_lower_rejects_malformed_instructions() -> Result<(), Error> {
        let context = MlirContext::new();
        let location = context.unknown_location().as_ref();
        let block = context.block_with_no_arguments();
        let state_type = ArrayType::scalar(DataType::Boolean);
        let regions = vec![
            unproject_plain_program(identity_branch(state_type.clone())),
            unproject_plain_program(identity_branch(state_type.clone())),
        ];

        // The plain array family cannot carry the condition and body regions, so loops lower only from the array IR
        // family.
        let mut lowering_context =
            LoweringContext::new(ProgramLoweringContext::new(), block.as_ref(), location).with_regions(regions.clone());
        let expected_message =
            "higher-order operation `while` must be stored directly in the enclosing backend operation family";
        assert!(matches!(
            WhileOperation::<ArrayType>::new().lower(&mut lowering_context, &[], &[], &[]),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::UnsupportedOperation { message })
                    if *message == expected_message,
            ),
        ));

        // An array IR loop needs exactly one condition region and one body region.
        let mut lowering_context = LoweringContext::new(ProgramLoweringContext::new(), block.as_ref(), location)
            .with_regions(Vec::<FlatProgram<Session>>::new());
        assert!(matches!(
            WhileOperation::<Type>::new().lower(&mut lowering_context, &[], &[], &[]),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::MalformedProgram(message))
                    if *message == "operation `while` declares 2 region slots but 0 regions were attached",
            ),
        ));

        // It also needs one input per loop state.
        let mut lowering_context =
            LoweringContext::new(ProgramLoweringContext::new(), block.as_ref(), location).with_regions(regions.clone());
        assert!(matches!(
            WhileOperation::<Type>::new().lower(&mut lowering_context, &[], &[], &[]),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::InvalidInputCount { expected: 1, actual: 0 }),
            ),
        ));

        // The body returns one output per loop state, and the condition returns only the predicate.
        let state_block = context.block(&[(state_type.lower(&context, location)?, location)]);
        let state = state_block.as_ref().argument(0)?.as_ref();
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(state_type.clone().into());
        let two_outputs = builder.build::<Vec<Constant>, Vec<Constant>>(
            vec![input, input],
            vec![Placeholder],
            vec![Placeholder; 2],
        )?;
        for regions in [vec![regions[0].clone(), two_outputs.clone()], vec![two_outputs, regions[1].clone()]] {
            let mut lowering_context =
                LoweringContext::new(ProgramLoweringContext::new(), state_block.as_ref(), location)
                    .with_regions(regions);
            assert!(matches!(
                WhileOperation::<Type>::new().lower(
                    &mut lowering_context,
                    &[state],
                    &[state_type.clone().into()],
                    &[state_type.clone().into()],
                ),
                Err(Error::Core(core_error)) if matches!(
                    core_error.as_ref(),
                    CoreError::Program(ProgramError::InvalidOutputCount { expected: 1, actual: 2 }),
                ),
            ));
        }
        Ok(())
    }

    #[test]
    fn test_while_operation_lower_bounded() -> Result<(), Error> {
        // A semantic iteration bound threads an internal `i64` counter through the `stablehlo.while` state. The
        // condition region conjoins `counter < bound` into the original predicate via `stablehlo.compare` plus
        // `stablehlo.and`, and the body region increments the counter via `stablehlo.add`. The operation's outputs
        // remain the original state elements.
        let state_type = ArrayType::scalar(DataType::Boolean);
        let while_operation = WhileOperation::new().with_iteration_bound(3)?;
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let condition_region = builder.import_program(unproject_plain_program(identity_branch(state_type.clone())));
        let body_region = builder.import_program(unproject_plain_program(identity_branch(state_type.clone())));
        let state = builder.add_input(state_type.clone().into());
        let output = builder.add_instruction(
            Operation::While(while_operation),
            vec![condition_region, body_region],
            vec![state],
            None,
        )?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        let stablehlo = program.to_rendered_mlir("main", &LoweringOptions::new())?;
        assert_eq!(
            stablehlo,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<i1>) -> tensor<i1> {
                    %c = stablehlo.constant dense<0> : tensor<i64>
                    %0:3 = stablehlo.while(%iterArg = %c, %iterArg_0 = %arg0, %iterArg_1 = %arg0) : tensor<i64>, \
                tensor<i1>, tensor<i1>
                    cond {
                      %c_2 = stablehlo.constant dense<3> : tensor<i64>
                      %1 = stablehlo.compare LT, %iterArg, %c_2, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                      %2 = stablehlo.and %iterArg_1, %1 : tensor<i1>
                      stablehlo.return %2 : tensor<i1>
                    } do {
                      %c_2 = stablehlo.constant dense<1> : tensor<i64>
                      %1 = stablehlo.add %iterArg, %c_2 : tensor<i64>
                      %c_3 = stablehlo.constant dense<3> : tensor<i64>
                      %2 = stablehlo.compare LT, %1, %c_3, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                      %3 = \"stablehlo.if\"(%2) ({
                        stablehlo.return %iterArg_0 : tensor<i1>
                      }, {
                        stablehlo.return %iterArg_1 : tensor<i1>
                      }) : (tensor<i1>) -> tensor<i1>
                      stablehlo.return %1, %iterArg_0, %3 : tensor<i64>, tensor<i1>, tensor<i1>
                    }
                    return %0#1 : tensor<i1>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_while_operation_lower_forwards_dimension_carries() -> Result<(), Error> {
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(9))?);
        let extent_type = DimensionType::from(extent.clone());
        let dynamic_vector_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(extent.clone())]));
        let scalar_type = ArrayType::scalar(DataType::F32);

        let condition = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let extent = builder.add_input(extent_type.clone().into());
            let predicate = builder.add_instruction(
                Operation::Compare(CompareOperation::new(ComparisonDirection::LessThan)),
                Vec::new(),
                vec![extent, extent],
                None,
            )?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![predicate], vec![Placeholder], vec![Placeholder])?
        };
        let body = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let extent = builder.add_input(extent_type.into());
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![extent], vec![Placeholder], vec![Placeholder])?
        };

        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let condition_region = builder.import_region(condition.entry_region_ref());
        let body_region = builder.import_region(body.entry_region_ref());
        let vector = builder.add_input(dynamic_vector_type.clone().into());
        let scalar = builder.add_input(scalar_type.clone().into());
        let extent = builder.add_instruction(
            DimensionSizeOperation::new(&dynamic_vector_type, 0)?,
            Vec::new(),
            vec![vector],
            None,
        )?[0];
        let carried_extent = builder.add_instruction(
            Operation::While(WhileOperation::new()),
            vec![condition_region, body_region],
            vec![extent],
            None,
        )?[0];
        let output = builder.add_instruction(
            DynamicBroadcastOperation::new(Vec::new()),
            Vec::new(),
            vec![scalar, carried_extent],
            None,
        )?[0];
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(
            vec![output],
            vec![Placeholder, Placeholder],
            vec![Placeholder],
        )?;
        let stablehlo = program.to_rendered_mlir("main", &LoweringOptions::new())?;

        assert_eq!(
            stablehlo,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<8xf32>, %arg1: tensor<f32>, %arg2: tensor<i32>) -> (tensor<?xf32, \
                #stablehlo.bounds<8>>, tensor<i64>) {
                    %0 = stablehlo.set_dimension_size %arg0, %arg2, dim = 0 : (tensor<8xf32>, tensor<i32>) -> \
                tensor<?xf32, #stablehlo.bounds<8>>
                    %1 = stablehlo.get_dimension_size %0, dim = 0 : (tensor<?xf32, #stablehlo.bounds<8>>) -> tensor<i32>
                    %2 = stablehlo.convert %1 : (tensor<i32>) -> tensor<i64>
                    %3 = stablehlo.while(%iterArg = %2) : tensor<i64>
                    cond {
                      %9 = stablehlo.compare LT, %iterArg, %iterArg, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                      stablehlo.return %9 : tensor<i1>
                    } do {
                      stablehlo.return %iterArg : tensor<i64>
                    }
                    %4 = stablehlo.broadcast_in_dim %arg1, dims = [] : (tensor<f32>) -> tensor<8xf32>
                    %5 = stablehlo.convert %3 : (tensor<i64>) -> tensor<i32>
                    %6 = stablehlo.set_dimension_size %4, %5, dim = 0 : (tensor<8xf32>, tensor<i32>) -> tensor<?xf32, \
                #stablehlo.bounds<8>>
                    %7 = stablehlo.get_dimension_size %6, dim = 0 : (tensor<?xf32, #stablehlo.bounds<8>>) -> tensor<i32>
                    %8 = stablehlo.convert %7 : (tensor<i32>) -> tensor<i64>
                    return %6, %8 : tensor<?xf32, #stablehlo.bounds<8>>, tensor<i64>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_while_operation_lower_execution() -> Result<(), Error> {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build()?;
        let scalar_type = replicated_scalar_type(&mesh, DataType::F32);

        // Loop `state = state + 1` while `state < 3`, starting from `0`.
        let condition = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let state = builder.add_input(scalar_type.clone().into());
            let literal = CoreArray::from_elements(scalar_type.clone(), &[3.0f32])?;
            let limit = builder.add_instruction(ConstantOperation::new(literal), Vec::new(), vec![], None)?[0];
            let predicate = builder.add_instruction(
                Operation::Array(ArrayOperation::Compare(CompareOperation::new(ComparisonDirection::LessThan))),
                Vec::new(),
                vec![state, limit],
                None,
            )?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(
                vec![predicate],
                vec![Placeholder; 1],
                vec![Placeholder; 1],
            )?
        };
        let body = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let state = builder.add_input(scalar_type.clone().into());
            let one = builder.add_instruction(OneOperation::new(scalar_type.clone()), Vec::new(), vec![], None)?[0];
            let next = builder.add_instruction(AddOperation::new(), Vec::new(), vec![state, one], None)?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![next], vec![Placeholder; 1], vec![Placeholder; 1])?
        };
        let operation = Operation::While(WhileOperation::new());

        let outputs =
            session.bind(operation, vec![condition, body], &[Value::Array(f32_scalar(&session, &mesh, 0.0))])?;
        assert_eq!(outputs.len(), 1);
        assert_eq!(read_first_shard::<f32>(client, program_array(&outputs[0])), vec![3.0]);
        Ok(())
    }

    #[test]
    fn test_while_operation_lower_execution_converts_refined_static_state_inputs() -> Result<(), Error> {
        // A loop input only needs to refine its state type, so a static `f64[3]` initial state feeds a loop state with
        // the bounded dynamic type `f64[rows]`. The static input is padded to the bound of the state type and given its
        // extent as its runtime size before it enters the loop. Because `rows` is loop invariant, the outputs take its
        // static extent, so the bounded loop results are sliced back to `f64[3]`. One iteration computes `[a, a + b]`.
        // The dynamic input leaves `rows = 3` unproven, so an entry guard checks its runtime size before the loop.
        let static_type = ArrayType::new_static(DataType::F64, [3]);
        let state_type = ArrayType::new(DataType::F64, Shape::new(vec![dynamic_dimension("rows", Some(5))]));
        let condition = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            builder.add_input(state_type.clone().into());
            builder.add_input(state_type.clone().into());
            let predicate = builder.add_constant(Constant::Boolean(true));
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![predicate], vec![Placeholder; 2], vec![Placeholder])?
        };
        let body = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let first = builder.add_input(state_type.clone().into());
            let second = builder.add_input(state_type.clone().into());
            let sum =
                builder.add_instruction(AddOperation::<ArrayType>::new(), Vec::new(), vec![first, second], None)?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(
                vec![first, sum],
                vec![Placeholder; 2],
                vec![Placeholder; 2],
            )?
        };
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let condition = builder.import_region(condition.entry_region_ref());
        let body = builder.import_region(body.entry_region_ref());
        let dynamic_input = builder.add_input(state_type.clone().into());
        let static_input = builder.add_input(static_type.clone().into());
        let outputs = builder
            .add_instruction(
                Operation::While(WhileOperation::new().with_iteration_bound(1)?),
                vec![condition, body],
                vec![dynamic_input, static_input],
                None,
            )?
            .to_vec();
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder; 2], vec![Placeholder; 2])?;
        assert_eq!(program.output_types(), vec![Type::Array(static_type.clone()), Type::Array(static_type.clone())]);

        let module = program.to_rendered_mlir("main", &LoweringOptions::new())?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4xf64>, %arg1: tensor<3xf64>, %arg2: tensor<i32>) -> (tensor<3xf64>, tensor<3xf64>) {
                    %0 = stablehlo.set_dimension_size %arg0, %arg2, dim = 0 : (tensor<4xf64>, tensor<i32>) -> tensor<?xf64, #stablehlo.bounds<4>>
                    %1 = stablehlo.get_dimension_size %0, dim = 0 : (tensor<?xf64, #stablehlo.bounds<4>>) -> tensor<i32>
                    %2 = stablehlo.convert %1 : (tensor<i32>) -> tensor<i64>
                    %c = stablehlo.constant dense<3> : tensor<i64>
                    %3 = stablehlo.compare EQ, %c, %2, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %4 = stablehlo.after_all  : !stablehlo.token
                    %5 = stablehlo.custom_call @ryft.assert(%3, %2, %c, %4) {api_version = 4 : i32, backend_config = {kind = "generic", label_0 = "expected", label_1 = "actual", label_count = 2 : i64, message = "input dimension `rows` must have one extent at the entry of `while`"}, has_side_effect = true} : (tensor<i1>, tensor<i64>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                    %c_0 = stablehlo.constant dense<3> : tensor<i32>
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                    %6 = stablehlo.pad %arg1, %cst, low = [0], high = [1], interior = [0] : (tensor<3xf64>, tensor<f64>) -> tensor<4xf64>
                    %7 = stablehlo.set_dimension_size %6, %c_0, dim = 0 : (tensor<4xf64>, tensor<i32>) -> tensor<?xf64, #stablehlo.bounds<4>>
                    %c_1 = stablehlo.constant dense<0> : tensor<i64>
                    %c_2 = stablehlo.constant dense<true> : tensor<i1>
                    %8:4 = stablehlo.while(%iterArg = %c_1, %iterArg_5 = %0, %iterArg_6 = %7, %iterArg_7 = %c_2) : tensor<i64>, tensor<?xf64, #stablehlo.bounds<4>>, tensor<?xf64, #stablehlo.bounds<4>>, tensor<i1>
                    cond {
                      %c_8 = stablehlo.constant dense<1> : tensor<i64>
                      %13 = stablehlo.compare LT, %iterArg, %c_8, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                      %14 = stablehlo.and %iterArg_7, %13 : tensor<i1>
                      stablehlo.return %14 : tensor<i1>
                    } do {
                      %13 = stablehlo.get_dimension_size %iterArg_5, dim = 0 : (tensor<?xf64, #stablehlo.bounds<4>>) -> tensor<i32>
                      %14 = stablehlo.set_dimension_size %iterArg_6, %13, dim = 0 : (tensor<?xf64, #stablehlo.bounds<4>>, tensor<i32>) -> tensor<?xf64, #stablehlo.bounds<4>>
                      %15 = stablehlo.add %iterArg_5, %14 : tensor<?xf64, #stablehlo.bounds<4>>
                      %c_8 = stablehlo.constant dense<1> : tensor<i64>
                      %16 = stablehlo.add %iterArg, %c_8 : tensor<i64>
                      %c_9 = stablehlo.constant dense<1> : tensor<i64>
                      %17 = stablehlo.compare LT, %16, %c_9, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                      %18 = "stablehlo.if"(%17) ({
                        %c_10 = stablehlo.constant dense<true> : tensor<i1>
                        stablehlo.return %c_10 : tensor<i1>
                      }, {
                        stablehlo.return %iterArg_7 : tensor<i1>
                      }) : (tensor<i1>) -> tensor<i1>
                      stablehlo.return %16, %iterArg_5, %15, %18 : tensor<i64>, tensor<?xf64, #stablehlo.bounds<4>>, tensor<?xf64, #stablehlo.bounds<4>>, tensor<i1>
                    }
                    %c_3 = stablehlo.constant dense<4> : tensor<i32>
                    %9 = stablehlo.set_dimension_size %8#1, %c_3, dim = 0 : (tensor<?xf64, #stablehlo.bounds<4>>, tensor<i32>) -> tensor<4xf64>
                    %10 = stablehlo.slice %9 [0:3] : (tensor<4xf64>) -> tensor<3xf64>
                    %c_4 = stablehlo.constant dense<4> : tensor<i32>
                    %11 = stablehlo.set_dimension_size %8#2, %c_4, dim = 0 : (tensor<?xf64, #stablehlo.bounds<4>>, tensor<i32>) -> tensor<4xf64>
                    %12 = stablehlo.slice %11 [0:3] : (tensor<4xf64>) -> tensor<3xf64>
                    return %10, %12 : tensor<3xf64>, tensor<3xf64>
                  }
                }
            "#},
        );
        let client = execution_client();
        assert_eq!(
            execute_mixed_program(
                client,
                &program,
                &[
                    MixedValue::Array(vec![1.0, 2.0, 3.0, 0.0], vec![4]),
                    MixedValue::Array(vec![10.0, 20.0, 30.0], vec![3])
                ],
                &[3],
                None,
            )?,
            vec![MixedValue::Array(vec![1.0, 2.0, 3.0], vec![3]), MixedValue::Array(vec![11.0, 22.0, 33.0], vec![3]),],
        );
        let error = execute_mixed_program(
            client,
            &program,
            &[MixedValue::Array(vec![1.0, 2.0, 3.0, 0.0], vec![4]), MixedValue::Array(vec![10.0, 20.0, 30.0], vec![3])],
            &[2],
            None,
        )
        .unwrap_err()
        .to_string();
        // The runtime appends its own context to the assertion message.
        assert!(error.contains("input dimension `rows` must have one extent at the entry of `while`"), "{error}");
        Ok(())
    }

    #[test]
    fn test_while_operation_lower_execution_converts_partially_refined_state_inputs() -> Result<(), Error> {
        // The second state has the type `f64[rows, cols]` and is fed an `f64[rows, 3]` input, so only `cols` is refined
        // while `rows` stays dynamic. The input conversion keeps the runtime size of `rows` and gives `cols` its static
        // extent, and the outputs take the type `f64[rows, 3]`, so the results are sliced along `cols` while keeping
        // the runtime size of `rows`. One bounded iteration computes `[a, a + b]`.
        let state_type = ArrayType::new(
            DataType::F64,
            Shape::new(vec![dynamic_dimension("rows", Some(5)), dynamic_dimension("cols", Some(5))]),
        );
        let input_type = ArrayType::new(
            DataType::F64,
            Shape::new(vec![state_type.shape().dimensions()[0].clone(), Dimension::Static(3)]),
        );
        let condition = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            builder.add_input(state_type.clone().into());
            builder.add_input(state_type.clone().into());
            let predicate = builder.add_constant(Constant::Boolean(true));
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![predicate], vec![Placeholder; 2], vec![Placeholder])?
        };
        let body = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let first = builder.add_input(state_type.clone().into());
            let second = builder.add_input(state_type.clone().into());
            let sum =
                builder.add_instruction(AddOperation::<ArrayType>::new(), Vec::new(), vec![first, second], None)?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(
                vec![first, sum],
                vec![Placeholder; 2],
                vec![Placeholder; 2],
            )?
        };
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let condition = builder.import_region(condition.entry_region_ref());
        let body = builder.import_region(body.entry_region_ref());
        let dynamic_input = builder.add_input(state_type.clone().into());
        let refined_input = builder.add_input(input_type.into());
        let outputs = builder
            .add_instruction(
                Operation::While(WhileOperation::new().with_iteration_bound(1)?),
                vec![condition, body],
                vec![dynamic_input, refined_input],
                None,
            )?
            .to_vec();
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder; 2], vec![Placeholder; 2])?;
        let first = [1.0, 2.0, 3.0, 0.0, 4.0, 5.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let second = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        assert_eq!(
            execute_mixed_program(
                execution_client(),
                &program,
                &[MixedValue::Array(first.to_vec(), vec![4, 4]), MixedValue::Array(second.to_vec(), vec![4, 3])],
                &[2, 3, 2],
                None,
            )?,
            vec![
                MixedValue::Array(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]),
                MixedValue::Array(vec![11.0, 22.0, 33.0, 44.0, 55.0, 66.0], vec![2, 3]),
                MixedValue::Dimension(2),
                MixedValue::Dimension(2),
            ],
        );
        Ok(())
    }

    #[test]
    fn test_while_operation_lower_threads_effectful_conditions() -> Result<(), Error> {
        // StableHLO condition regions cannot return tokens. The lowering therefore evaluates an effectful scalar
        // condition once before the loop and once after each body execution, carrying its predicate through the loop
        // state so assertions and prints remain on their independent enclosing effect chains.
        let state_type = ArrayType::scalar(DataType::Boolean);
        let condition = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let state = builder.add_input(state_type.clone().into());
            builder.add_instruction(
                AssertOperation::<Type>::new("condition must be true"),
                Vec::new(),
                vec![state],
                None,
            )?;
            let predicate = builder.add_instruction(
                PrintOperation::<ArrayType>::new("condition"),
                Vec::new(),
                vec![state],
                None,
            )?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![predicate], vec![Placeholder], vec![Placeholder])?
        };
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let condition_region = builder.import_region(condition.entry_region_ref());
        let body_region = builder.import_program(unproject_plain_program(identity_branch(state_type.clone())));
        let state = builder.add_input(state_type.clone().into());
        let output = builder.add_instruction(
            Operation::While(WhileOperation::new().with_iteration_bound(1)?),
            vec![condition_region, body_region],
            vec![state],
            None,
        )?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        let stablehlo = program.to_rendered_mlir("main", &LoweringOptions::new())?;
        assert_eq!(
            stablehlo,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<i1>) -> tensor<i1> {
                    %c = stablehlo.constant dense<0> : tensor<i64>
                    %0 = stablehlo.after_all  : !stablehlo.token
                    %1 = stablehlo.custom_call @ryft.assert(%arg0, %0) {api_version = 4 : i32, backend_config = {kind \
                = \"generic\", label_count = 0 : i64, message = \"condition must be true\"}, has_side_effect = true} : \
                (tensor<i1>, !stablehlo.token) -> !stablehlo.token
                    %2 = stablehlo.after_all  : !stablehlo.token
                    %3 = stablehlo.custom_call @ryft.print(%arg0, %2) {api_version = 4 : i32, backend_config = {label \
                = \"condition\"}, has_side_effect = true, operand_layouts = [dense<> : tensor<0xindex>, dense<> : \
                tensor<0xindex>], result_layouts = [dense<> : tensor<0xindex>]} : (tensor<i1>, !stablehlo.token) -> \
                !stablehlo.token
                    %4:5 = stablehlo.while(%iterArg = %c, %iterArg_0 = %arg0, %iterArg_1 = %arg0, %iterArg_2 = %1, \
                %iterArg_3 = %3) : tensor<i64>, tensor<i1>, tensor<i1>, !stablehlo.token, !stablehlo.token
                    cond {
                      %c_4 = stablehlo.constant dense<1> : tensor<i64>
                      %5 = stablehlo.compare LT, %iterArg, %c_4, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                      %6 = stablehlo.and %iterArg_1, %5 : tensor<i1>
                      stablehlo.return %6 : tensor<i1>
                    } do {
                      %c_4 = stablehlo.constant dense<1> : tensor<i64>
                      %5 = stablehlo.add %iterArg, %c_4 : tensor<i64>
                      %c_5 = stablehlo.constant dense<1> : tensor<i64>
                      %6 = stablehlo.compare LT, %5, %c_5, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                      %7:3 = \"stablehlo.if\"(%6) ({
                        %8 = stablehlo.custom_call @ryft.assert(%iterArg_0, %iterArg_2) {api_version = 4 : i32, \
                backend_config = {kind = \"generic\", label_count = 0 : i64, message = \"condition must be true\"}, \
                has_side_effect = true} : (tensor<i1>, !stablehlo.token) -> !stablehlo.token
                        %9 = stablehlo.custom_call @ryft.print(%iterArg_0, %iterArg_3) {api_version = 4 : i32, \
                backend_config = {label = \"condition\"}, has_side_effect = true, operand_layouts = [dense<> : \
                tensor<0xindex>, dense<> : tensor<0xindex>], result_layouts = [dense<> : tensor<0xindex>]} : \
                (tensor<i1>, !stablehlo.token) -> !stablehlo.token
                        stablehlo.return %iterArg_0, %8, %9 : tensor<i1>, !stablehlo.token, !stablehlo.token
                      }, {
                        stablehlo.return %iterArg_1, %iterArg_2, %iterArg_3 : tensor<i1>, !stablehlo.token, \
                !stablehlo.token
                      }) : (tensor<i1>) -> (tensor<i1>, !stablehlo.token, !stablehlo.token)
                      stablehlo.return %5, %iterArg_0, %7#0, %7#1, %7#2 : tensor<i64>, tensor<i1>, tensor<i1>, \
                !stablehlo.token, !stablehlo.token
                    }
                    return %4#1 : tensor<i1>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_while_operation_lower_execution_orders_condition_and_body_effects() -> Result<(), Error> {
        // A false entry predicate runs the condition once and the body never, natural termination runs the condition
        // once more than the body, and truncation at the bound runs it only before each permitted body execution. An
        // unbounded loop re-evaluates its effectful condition directly in the body, and a bounded one does so in a
        // conditional that skips it at the bound.
        let state_type = ArrayType::scalar(DataType::F64);
        let condition = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let state = builder.add_input(state_type.clone().into());
            let state = builder.add_instruction(
                PrintOperation::<ArrayType>::new("condition"),
                Vec::new(),
                vec![state],
                None,
            )?[0];
            let predicate = positive(&mut builder, state)?;
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![predicate], vec![Placeholder], vec![Placeholder])
        }?;
        let body = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let state = builder.add_input(state_type.clone().into());
            let one = builder.add_instruction(OneLikeOperation::<ArrayType>::new(), Vec::new(), vec![state], None)?[0];
            let next = builder.add_instruction(SubOperation::new(), Vec::new(), vec![state, one], None)?[0];
            let next =
                builder.add_instruction(PrintOperation::<ArrayType>::new("body"), Vec::new(), vec![next], None)?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![next], vec![Placeholder], vec![Placeholder])
        }?;
        let program = |iteration_bound: Option<usize>| -> Result<_, Error> {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let condition_region = builder.import_region(condition.entry_region_ref());
            let body_region = builder.import_region(body.entry_region_ref());
            let state = builder.add_input(state_type.clone().into());
            let output = builder.add_instruction(
                Operation::While(WhileOperation::new().with_iteration_bound(iteration_bound)?),
                vec![condition_region, body_region],
                vec![state],
                None,
            )?[0];
            Ok(builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?)
        };
        let (unbounded, bounded) = (program(None)?, program(Some(2))?);
        let client = execution_client();
        ensure_print_handler_is_registered(client)?;
        for (program, input, expected, expected_lines) in [
            (&unbounded, -1.0, -1.0, vec!["condition: -1.0"]),
            (
                &unbounded,
                2.0,
                0.0,
                vec!["condition: 2.0", "body: 1.0", "condition: 1.0", "body: 0.0", "condition: 0.0"],
            ),
            (&bounded, -1.0, -1.0, vec!["condition: -1.0"]),
            (&bounded, 1.0, 0.0, vec!["condition: 1.0", "body: 0.0", "condition: 0.0"]),
            (&bounded, 5.0, 3.0, vec!["condition: 5.0", "body: 4.0", "condition: 4.0", "body: 3.0"]),
        ] {
            let prints = PrintCapture::new();
            let outputs =
                execute_mixed_program(client, program, &[MixedValue::Array(vec![input], vec![])], &[], Some(&prints));
            let lines = prints.take_lines();
            assert_eq!(outputs?, vec![MixedValue::Array(vec![expected], vec![])], "input {input}");
            assert_eq!(lines, expected_lines, "input {input}");
        }
        Ok(())
    }

    #[test]
    fn test_while_operation_lower_execution_batched_predicate() -> Result<(), Error> {
        // A batched predicate, which holds one value per batch item, lowers with masked semantics. The loop carries the
        // `bool[3]` predicate through its state, so the condition is evaluated once before the loop and once after
        // each body run, the condition region `or`-reduces the carried predicate into the scalar continuation
        // decision, and the body selects per batch item between the body's candidate update and the carried state,
        // freezing finished batch items. The predicate shape equals the state shape here, so no broadcast is needed for
        // the mask. The countdown `while (x > 0) { x - 1 }` over the items `[3, 1, 2]` terminates them after 3, 1, and
        // 2 iterations, so all of them land at 0, whereas a masking bug or a finished item that rejoins the loop would
        // leave non-zero or negative items.
        let state_type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(3)]));
        let condition = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let state = builder.add_input(state_type.clone().into());
            let predicate = positive(&mut builder, state)?;
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![predicate], vec![Placeholder], vec![Placeholder])
        }?;
        let body = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let state = builder.add_input(state_type.clone().into());
            let one = builder.add_instruction(OneLikeOperation::<ArrayType>::new(), Vec::new(), vec![state], None)?[0];
            let next = builder.add_instruction(SubOperation::new(), Vec::new(), vec![state, one], None)?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![next], vec![Placeholder], vec![Placeholder])
        }?;
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let condition_region = builder.import_region(condition.entry_region_ref());
        let body_region = builder.import_region(body.entry_region_ref());
        let state = builder.add_input(state_type.clone().into());
        let output = builder.add_instruction(
            Operation::While(WhileOperation::new()),
            vec![condition_region, body_region],
            vec![state],
            None,
        )?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        assert_eq!(
            lowered_mixed_module(&program)?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<3xf64>) -> tensor<3xf64> {
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                    %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f64>) -> tensor<3xf64>
                    %1 = stablehlo.compare GT, %arg0, %0, FLOAT : (tensor<3xf64>, tensor<3xf64>) -> tensor<3xi1>
                    %2:2 = stablehlo.while(%iterArg = %arg0, %iterArg_0 = %1) : tensor<3xf64>, tensor<3xi1>
                    cond {
                      %c = stablehlo.constant dense<false> : tensor<i1>
                      %3 = stablehlo.reduce(%iterArg_0 init: %c) applies stablehlo.or across dimensions = [0] : \
                (tensor<3xi1>, tensor<i1>) -> tensor<i1>
                      stablehlo.return %3 : tensor<i1>
                    } do {
                      %cst_1 = stablehlo.constant dense<1.000000e+00> : tensor<f64>
                      %3 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f64>) -> tensor<3xf64>
                      %4 = stablehlo.subtract %iterArg, %3 : tensor<3xf64>
                      %5 = stablehlo.select %iterArg_0, %4, %iterArg : tensor<3xi1>, tensor<3xf64>
                      %cst_2 = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                      %6 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f64>) -> tensor<3xf64>
                      %7 = stablehlo.compare GT, %5, %6, FLOAT : (tensor<3xf64>, tensor<3xf64>) -> tensor<3xi1>
                      stablehlo.return %5, %7 : tensor<3xf64>, tensor<3xi1>
                    }
                    return %2#0 : tensor<3xf64>
                  }
                }
            "},
        );
        assert_eq!(
            execute_mixed_program(
                execution_client(),
                &program,
                &[MixedValue::Array(vec![3.0, 1.0, 2.0], vec![3])],
                &[],
                None,
            )?,
            vec![MixedValue::Array(vec![0.0, 0.0, 0.0], vec![3])],
        );
        Ok(())
    }

    #[test]
    fn test_while_operation_lower_batched_predicate_broadcasts_masks_over_dynamic_axes() -> Result<(), Error> {
        // A bounded state axis gives each dynamic mask axis the actual extent of the state with
        // `stablehlo.set_dimension_size`, rather than its capacity, and an unbounded one broadcasts the mask to the
        // runtime shape of the state with `stablehlo.dynamic_broadcast_in_dim`.
        for (upper_bound, expected) in [
            (
                Some(5),
                indoc! {"
                    module {
                      func.func @main(%arg0: tensor<2xi1>, %arg1: tensor<2x4x4xf32>, %arg2: tensor<i32>, %arg3: \
                    tensor<i32>) -> (tensor<2x?x?xf32, #stablehlo.bounds<?, 4, 4>>, tensor<i64>, tensor<i64>) {
                        %0 = stablehlo.set_dimension_size %arg1, %arg2, dim = 1 : (tensor<2x4x4xf32>, tensor<i32>) -> \
                    tensor<2x?x4xf32, #stablehlo.bounds<?, 4, ?>>
                        %1 = stablehlo.set_dimension_size %0, %arg3, dim = 2 : (tensor<2x?x4xf32, #stablehlo.bounds<?, \
                    4, ?>>, tensor<i32>) -> tensor<2x?x?xf32, #stablehlo.bounds<?, 4, 4>>
                        %c = stablehlo.constant dense<0> : tensor<i64>
                        %2:4 = stablehlo.while(%iterArg = %c, %iterArg_0 = %arg0, %iterArg_1 = %1, %iterArg_2 = %arg0) \
                    : tensor<i64>, tensor<2xi1>, tensor<2x?x?xf32, #stablehlo.bounds<?, 4, 4>>, tensor<2xi1>
                        cond {
                          %c_3 = stablehlo.constant dense<false> : tensor<i1>
                          %7 = stablehlo.reduce(%iterArg_2 init: %c_3) applies stablehlo.or across dimensions = [0] : \
                    (tensor<2xi1>, tensor<i1>) -> tensor<i1>
                          %c_4 = stablehlo.constant dense<2> : tensor<i64>
                          %8 = stablehlo.compare LT, %iterArg, %c_4, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                          %9 = stablehlo.and %7, %8 : tensor<i1>
                          stablehlo.return %9 : tensor<i1>
                        } do {
                          %7 = stablehlo.select %iterArg_2, %iterArg_0, %iterArg_0 : tensor<2xi1>, tensor<2xi1>
                          %8 = stablehlo.broadcast_in_dim %iterArg_2, dims = [0] : (tensor<2xi1>) -> tensor<2x4x4xi1>
                          %9 = stablehlo.get_dimension_size %iterArg_1, dim = 1 : (tensor<2x?x?xf32, \
                    #stablehlo.bounds<?, 4, 4>>) -> tensor<i32>
                          %10 = stablehlo.set_dimension_size %8, %9, dim = 1 : (tensor<2x4x4xi1>, tensor<i32>) -> \
                    tensor<2x?x4xi1, #stablehlo.bounds<?, 4, ?>>
                          %11 = stablehlo.get_dimension_size %iterArg_1, dim = 2 : (tensor<2x?x?xf32, \
                    #stablehlo.bounds<?, 4, 4>>) -> tensor<i32>
                          %12 = stablehlo.set_dimension_size %10, %11, dim = 2 : (tensor<2x?x4xi1, \
                    #stablehlo.bounds<?, 4, ?>>, tensor<i32>) -> tensor<2x?x?xi1, #stablehlo.bounds<?, 4, 4>>
                          %13 = stablehlo.select %12, %iterArg_1, %iterArg_1 : tensor<2x?x?xi1, #stablehlo.bounds<?, \
                    4, 4>>, tensor<2x?x?xf32, #stablehlo.bounds<?, 4, 4>>
                          %c_3 = stablehlo.constant dense<1> : tensor<i64>
                          %14 = stablehlo.add %iterArg, %c_3 : tensor<i64>
                          %c_4 = stablehlo.constant dense<2> : tensor<i64>
                          %15 = stablehlo.compare LT, %14, %c_4, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                          %16 = \"stablehlo.if\"(%15) ({
                            stablehlo.return %7 : tensor<2xi1>
                          }, {
                            stablehlo.return %iterArg_2 : tensor<2xi1>
                          }) : (tensor<i1>) -> tensor<2xi1>
                          stablehlo.return %14, %7, %13, %16 : tensor<i64>, tensor<2xi1>, tensor<2x?x?xf32, \
                    #stablehlo.bounds<?, 4, 4>>, tensor<2xi1>
                        }
                        %3 = stablehlo.get_dimension_size %2#2, dim = 1 : (tensor<2x?x?xf32, #stablehlo.bounds<?, 4, \
                    4>>) -> tensor<i32>
                        %4 = stablehlo.convert %3 : (tensor<i32>) -> tensor<i64>
                        %5 = stablehlo.get_dimension_size %2#2, dim = 2 : (tensor<2x?x?xf32, #stablehlo.bounds<?, 4, \
                    4>>) -> tensor<i32>
                        %6 = stablehlo.convert %5 : (tensor<i32>) -> tensor<i64>
                        return %2#2, %4, %6 : tensor<2x?x?xf32, #stablehlo.bounds<?, 4, 4>>, tensor<i64>, tensor<i64>
                      }
                    }
                "},
            ),
            (
                None,
                indoc! {"
                    module {
                      func.func @main(%arg0: tensor<2xi1>, %arg1: tensor<2x?x?xf32>) -> tensor<2x?x?xf32> {
                        %c = stablehlo.constant dense<0> : tensor<i64>
                        %0:4 = stablehlo.while(%iterArg = %c, %iterArg_0 = %arg0, %iterArg_1 = %arg1, %iterArg_2 = \
                    %arg0) : tensor<i64>, tensor<2xi1>, tensor<2x?x?xf32>, tensor<2xi1>
                        cond {
                          %c_3 = stablehlo.constant dense<false> : tensor<i1>
                          %1 = stablehlo.reduce(%iterArg_2 init: %c_3) applies stablehlo.or across dimensions = [0] : \
                    (tensor<2xi1>, tensor<i1>) -> tensor<i1>
                          %c_4 = stablehlo.constant dense<2> : tensor<i64>
                          %2 = stablehlo.compare LT, %iterArg, %c_4, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                          %3 = stablehlo.and %1, %2 : tensor<i1>
                          stablehlo.return %3 : tensor<i1>
                        } do {
                          %1 = stablehlo.select %iterArg_2, %iterArg_0, %iterArg_0 : tensor<2xi1>, tensor<2xi1>
                          %2 = stablehlo.get_dimension_size %iterArg_1, dim = 0 : (tensor<2x?x?xf32>) -> tensor<i32>
                          %3 = stablehlo.convert %2 : (tensor<i32>) -> tensor<i64>
                          %4 = stablehlo.get_dimension_size %iterArg_1, dim = 1 : (tensor<2x?x?xf32>) -> tensor<i32>
                          %5 = stablehlo.convert %4 : (tensor<i32>) -> tensor<i64>
                          %6 = stablehlo.get_dimension_size %iterArg_1, dim = 2 : (tensor<2x?x?xf32>) -> tensor<i32>
                          %7 = stablehlo.convert %6 : (tensor<i32>) -> tensor<i64>
                          %8 = stablehlo.reshape %3 : (tensor<i64>) -> tensor<1xi64>
                          %9 = stablehlo.reshape %5 : (tensor<i64>) -> tensor<1xi64>
                          %10 = stablehlo.reshape %7 : (tensor<i64>) -> tensor<1xi64>
                          %11 = stablehlo.concatenate %8, %9, %10, dim = 0 : (tensor<1xi64>, tensor<1xi64>, \
                    tensor<1xi64>) -> tensor<3xi64>
                          %12 = stablehlo.dynamic_broadcast_in_dim %iterArg_2, %11, dims = [0] : (tensor<2xi1>, \
                    tensor<3xi64>) -> tensor<?x?x?xi1>
                          %cast = tensor.cast %12 : tensor<?x?x?xi1> to tensor<2x?x?xi1>
                          %13 = stablehlo.select %cast, %iterArg_1, %iterArg_1 : tensor<2x?x?xi1>, tensor<2x?x?xf32>
                          %c_3 = stablehlo.constant dense<1> : tensor<i64>
                          %14 = stablehlo.add %iterArg, %c_3 : tensor<i64>
                          %c_4 = stablehlo.constant dense<2> : tensor<i64>
                          %15 = stablehlo.compare LT, %14, %c_4, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                          %16 = \"stablehlo.if\"(%15) ({
                            stablehlo.return %1 : tensor<2xi1>
                          }, {
                            stablehlo.return %iterArg_2 : tensor<2xi1>
                          }) : (tensor<i1>) -> tensor<2xi1>
                          stablehlo.return %14, %1, %13, %16 : tensor<i64>, tensor<2xi1>, tensor<2x?x?xf32>, \
                    tensor<2xi1>
                        }
                        return %0#2 : tensor<2x?x?xf32>
                      }
                    }
                "},
            ),
        ] {
            let predicate_type = ArrayType::new(DataType::Boolean, Shape::new(vec![Dimension::Static(2)]));
            let state_type = ArrayType::new(
                DataType::F32,
                Shape::new(vec![
                    Dimension::Static(2),
                    dynamic_dimension("rows", upper_bound),
                    dynamic_dimension("columns", upper_bound),
                ]),
            );
            let condition = {
                let mut builder = ProgramBuilder::<Constant, Operation>::new();
                let predicate = builder.add_input(predicate_type.clone().into());
                builder.add_input(state_type.clone().into());
                builder.build::<Vec<Constant>, Vec<Constant>>(
                    vec![predicate],
                    vec![Placeholder, Placeholder],
                    vec![Placeholder],
                )?
            };
            let body = {
                let mut builder = ProgramBuilder::<Constant, Operation>::new();
                let predicate = builder.add_input(predicate_type.clone().into());
                let state = builder.add_input(state_type.clone().into());
                builder.build::<Vec<Constant>, Vec<Constant>>(
                    vec![predicate, state],
                    vec![Placeholder, Placeholder],
                    vec![Placeholder, Placeholder],
                )?
            };
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let condition = builder.import_region(condition.entry_region_ref());
            let body = builder.import_region(body.entry_region_ref());
            let predicate = builder.add_input(predicate_type.clone().into());
            let state = builder.add_input(state_type.clone().into());
            let output = builder.add_instruction(
                Operation::While(WhileOperation::new().with_iteration_bound(2)?),
                vec![condition, body],
                vec![predicate, state],
                None,
            )?[1];
            let program = builder.build::<Vec<Constant>, Vec<Constant>>(
                vec![output],
                vec![Placeholder, Placeholder],
                vec![Placeholder],
            )?;
            let module = program.to_rendered_mlir("main", &LoweringOptions::new())?;

            assert_eq!(module, expected, "upper bound {upper_bound:?}");
        }
        Ok(())
    }

    #[test]
    fn test_while_operation_lower_batched_predicate_passes_loop_invariant_dimensions() -> Result<(), Error> {
        // A loop with a batched predicate may also carry a first-class dimension, which the relaxed `WhileType`
        // contract requires to be loop invariant. Masking a carry that is loop invariant is the identity, so the
        // lowering threads the body's dimension output on directly. Only the array carry gets a `stablehlo.select`,
        // while the condition region still `or`-reduces the batched predicate into the scalar continuation decision.
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(9))?);
        let extent_type = DimensionType::from(extent.clone());
        let dynamic_vector_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(extent)]));
        let state_type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(3)]));
        let condition = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            builder.add_input(extent_type.clone().into());
            let state = builder.add_input(state_type.clone().into());
            let predicate = positive(&mut builder, state)?;
            builder.build::<Vec<Constant>, Vec<Constant>>(
                vec![predicate],
                vec![Placeholder, Placeholder],
                vec![Placeholder],
            )
        }?;
        let body = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let carried_extent = builder.add_input(extent_type.into());
            let state = builder.add_input(state_type.clone().into());
            let one = builder.add_instruction(OneLikeOperation::<ArrayType>::new(), Vec::new(), vec![state], None)?[0];
            let next = builder.add_instruction(SubOperation::new(), Vec::new(), vec![state, one], None)?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(
                vec![carried_extent, next],
                vec![Placeholder, Placeholder],
                vec![Placeholder, Placeholder],
            )
        }?;
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let condition_region = builder.import_region(condition.entry_region_ref());
        let body_region = builder.import_region(body.entry_region_ref());
        let vector = builder.add_input(dynamic_vector_type.clone().into());
        let state = builder.add_input(state_type.clone().into());
        let extent = builder.add_instruction(
            DimensionSizeOperation::new(&dynamic_vector_type, 0)?,
            Vec::new(),
            vec![vector],
            None,
        )?[0];
        let output = builder.add_instruction(
            Operation::While(WhileOperation::new()),
            vec![condition_region, body_region],
            vec![extent, state],
            None,
        )?[1];
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(
            vec![output],
            vec![Placeholder, Placeholder],
            vec![Placeholder],
        )?;
        let stablehlo = program.to_rendered_mlir("main", &LoweringOptions::new())?;

        // The condition region `or`-reduces the carried `tensor<3xi1>` predicate, the array carry takes one
        // `stablehlo.select` against the carried predicate, and the dimension carry (i.e., `%iterArg`) is returned
        // unmasked exactly as the body produced it.
        assert_eq!(
            stablehlo,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<8xf32>, %arg1: tensor<3xf64>, %arg2: tensor<i32>) -> tensor<3xf64> {
                    %0 = stablehlo.set_dimension_size %arg0, %arg2, dim = 0 : (tensor<8xf32>, tensor<i32>) -> tensor<?xf32, #stablehlo.bounds<8>>
                    %1 = stablehlo.get_dimension_size %0, dim = 0 : (tensor<?xf32, #stablehlo.bounds<8>>) -> tensor<i32>
                    %2 = stablehlo.convert %1 : (tensor<i32>) -> tensor<i64>
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                    %3 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f64>) -> tensor<3xf64>
                    %4 = stablehlo.compare GT, %arg1, %3, FLOAT : (tensor<3xf64>, tensor<3xf64>) -> tensor<3xi1>
                    %5:3 = stablehlo.while(%iterArg = %2, %iterArg_0 = %arg1, %iterArg_1 = %4) : tensor<i64>, tensor<3xf64>, tensor<3xi1>
                    cond {
                      %c = stablehlo.constant dense<false> : tensor<i1>
                      %6 = stablehlo.reduce(%iterArg_1 init: %c) applies stablehlo.or across dimensions = [0] : (tensor<3xi1>, tensor<i1>) -> tensor<i1>
                      stablehlo.return %6 : tensor<i1>
                    } do {
                      %cst_2 = stablehlo.constant dense<1.000000e+00> : tensor<f64>
                      %6 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f64>) -> tensor<3xf64>
                      %7 = stablehlo.subtract %iterArg_0, %6 : tensor<3xf64>
                      %8 = stablehlo.select %iterArg_1, %7, %iterArg_0 : tensor<3xi1>, tensor<3xf64>
                      %cst_3 = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                      %9 = stablehlo.broadcast_in_dim %cst_3, dims = [] : (tensor<f64>) -> tensor<3xf64>
                      %10 = stablehlo.compare GT, %8, %9, FLOAT : (tensor<3xf64>, tensor<3xf64>) -> tensor<3xi1>
                      stablehlo.return %iterArg, %8, %10 : tensor<i64>, tensor<3xf64>, tensor<3xi1>
                    }
                    return %5#1 : tensor<3xf64>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_while_operation_lower_constrains_explicit_output_shardings() -> Result<(), Error> {
        // The body negates an `f32[8]` vector sharded over the explicit mesh axis `x` while it counts its iterations up
        // to a replicated limit. Each output of the loop is constrained to the placement that its type states.
        let (client, mesh) = two_device_mesh(MeshAxisType::Explicit)?;
        let scalar_sharding = Sharding::replicated(mesh.logical_mesh().clone(), 0);
        let vector_sharding = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])])?;
        let scalar_type = ArrayType::scalar(DataType::F32).with_sharding(scalar_sharding.clone())?;
        let vector_type = ArrayType::new_static(DataType::F32, [8]).with_sharding(vector_sharding.clone())?;
        let state_types = [scalar_type.clone(), scalar_type.clone(), vector_type.clone()];
        let loop_condition = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let inputs = state_types.iter().map(|r#type| builder.add_input(r#type.clone().into())).collect::<Vec<_>>();
            let predicate = builder.add_instruction(
                compare(ComparisonDirection::LessThan),
                Vec::new(),
                vec![inputs[0], inputs[1]],
                None,
            )?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![predicate], vec![Placeholder; 3], vec![Placeholder])?
        };
        let loop_body = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let inputs = state_types.iter().map(|r#type| builder.add_input(r#type.clone().into())).collect::<Vec<_>>();
            let (index, limit, vector) = (inputs[0], inputs[1], inputs[2]);
            let one = builder.add_instruction(OneLikeOperation::<ArrayType>::new(), Vec::new(), vec![index], None)?[0];
            let index = builder.add_instruction(AddOperation::new(), Vec::new(), vec![index, one], None)?[0];
            let vector = builder.add_instruction(NegOperation::new(), Vec::new(), vec![vector], None)?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(
                vec![index, limit, vector],
                vec![Placeholder; 3],
                vec![Placeholder; 3],
            )?
        };
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let condition_region = builder.import_region(loop_condition.entry_region_ref());
        let body_region = builder.import_region(loop_body.entry_region_ref());
        let inputs = state_types.iter().map(|r#type| builder.add_input(r#type.clone().into())).collect::<Vec<_>>();
        let vector = builder.add_instruction(
            Operation::While(WhileOperation::new()),
            vec![condition_region, body_region],
            inputs,
            None,
        )?[2];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![vector], vec![Placeholder; 3], vec![Placeholder])?;
        assert_eq!(
            program.to_string(),
            formatdoc!(
                "
                lambda %0:{scalar}, %1:{scalar}, %2:{vector} .
                let %3:{scalar}, %4:{scalar}, %5:{vector} = while %0 %1 %2 [
                    condition={{
                        lambda %0:{scalar}, %1:{scalar}, %2:{vector} .
                        let %3:{predicate} = compare [direction=LessThan] %0 %1
                        in (%3)
                    }},
                    body={{
                        lambda %0:{scalar}, %1:{scalar}, %2:{vector} .
                        let %3:{scalar} = one_like %0
                            %4:{scalar} = add %0 %3
                            %5:{vector} = neg %2
                        in (%4, %1, %5)
                    }},
                ]
                in (%5)",
                scalar = "f32[][sharding={mesh<['x'=2:explicit]>, []}]",
                vector = "f32[8][sharding={mesh<['x'=2:explicit]>, [{'x'}]}]",
                predicate = "bool[][sharding={mesh<['x'=2:explicit]>, []}]",
            ),
        );
        let module = program.to_rendered_mlir(
            "main",
            &LoweringOptions::new()
                .without_pruning()
                .with_input_types(&state_types)
                .with_output_types(&vector_type)
                .without_boundary_shardings()
                .with_exact_input_shardings(vec![
                    Some(scalar_sharding.clone()),
                    Some(scalar_sharding),
                    Some(vector_sharding.clone()),
                ])
                .with_exact_output_shardings(vec![Some(vector_sharding)]),
        )?;
        assert_eq!(
            module,
            indoc! {"
                module {
                  sdy.mesh @mesh = <[\"x\"=2]>
                  func.func @main(%arg0: tensor<f32> {sdy.sharding = #sdy.sharding<@mesh, [], replicated={\"x\"}>}, \
                %arg1: tensor<f32> {sdy.sharding = #sdy.sharding<@mesh, [], replicated={\"x\"}>}, %arg2: tensor<8xf32> \
                {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}]>}) -> (tensor<8xf32> {sdy.sharding = \
                #sdy.sharding<@mesh, [{\"x\"}]>}) {
                    %0:3 = stablehlo.while(%iterArg = %arg0, %iterArg_0 = %arg1, %iterArg_1 = %arg2) : tensor<f32>, \
                tensor<f32>, tensor<8xf32>
                    cond {
                      %4 = stablehlo.compare LT, %iterArg, %iterArg_0, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                      stablehlo.return %4 : tensor<i1>
                    } do {
                      %cst = stablehlo.constant dense<1.000000e+00> : tensor<f32>
                      %4 = sdy.sharding_constraint %cst <@mesh, [], replicated={\"x\"}> : tensor<f32>
                      %5 = stablehlo.add %iterArg, %4 : tensor<f32>
                      %6 = stablehlo.negate %iterArg_1 : tensor<8xf32>
                      stablehlo.return %5, %iterArg_0, %6 : tensor<f32>, tensor<f32>, tensor<8xf32>
                    }
                    %1 = sdy.sharding_constraint %0#0 <@mesh, [], replicated={\"x\"}> : tensor<f32>
                    %2 = sdy.sharding_constraint %0#1 <@mesh, [], replicated={\"x\"}> : tensor<f32>
                    %3 = sdy.sharding_constraint %0#2 <@mesh, [{\"x\"}]> : tensor<8xf32>
                    return %3 : tensor<8xf32>
                  }
                }
            "},
        );
        let values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        // Three iterations negate the vector three times.
        assert_eq!(
            execute_on_two_devices(
                client,
                &mesh,
                &module,
                &[(&scalar_type, None, &[0.0]), (&scalar_type, None, &[3.0]), (&vector_type, None, &values)],
                None,
            )?,
            vec![vec![vec![-1.0, -2.0, -3.0, -4.0]], vec![vec![-5.0, -6.0, -7.0, -8.0]]],
        );
        Ok(())
    }

    #[test]
    fn test_while_operation_lower_execution_prints_once_on_two_devices() -> Result<(), Error> {
        // A module-level pass runs every print of a module that spans several devices on its first device only,
        // including the prints in the condition and body regions of a loop, so each evaluation prints one line.
        let (client, mesh) = two_device_mesh(MeshAxisType::Explicit)?;
        ensure_print_handler_is_registered(client)?;
        let scalar_sharding = Sharding::replicated(mesh.logical_mesh().clone(), 0);
        let vector_sharding = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])])?;
        let scalar_type = ArrayType::scalar(DataType::F32).with_sharding(scalar_sharding.clone())?;
        let vector_type = ArrayType::new_static(DataType::F32, [8]).with_sharding(vector_sharding.clone())?;
        let state_types = [scalar_type.clone(), scalar_type.clone(), vector_type.clone()];
        let loop_condition = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let inputs = state_types.iter().map(|r#type| builder.add_input(r#type.clone().into())).collect::<Vec<_>>();
            let index = builder.add_instruction(
                PrintOperation::<ArrayType>::new("condition"),
                Vec::new(),
                vec![inputs[0]],
                None,
            )?[0];
            let predicate = builder.add_instruction(
                compare(ComparisonDirection::LessThan),
                Vec::new(),
                vec![index, inputs[1]],
                None,
            )?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![predicate], vec![Placeholder; 3], vec![Placeholder])?
        };
        let loop_body = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let inputs = state_types.iter().map(|r#type| builder.add_input(r#type.clone().into())).collect::<Vec<_>>();
            let (index, limit, vector) = (inputs[0], inputs[1], inputs[2]);
            let one = builder.add_instruction(OneLikeOperation::<ArrayType>::new(), Vec::new(), vec![index], None)?[0];
            let index = builder.add_instruction(AddOperation::new(), Vec::new(), vec![index, one], None)?[0];
            let index =
                builder.add_instruction(PrintOperation::<ArrayType>::new("body"), Vec::new(), vec![index], None)?[0];
            let vector = builder.add_instruction(NegOperation::new(), Vec::new(), vec![vector], None)?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(
                vec![index, limit, vector],
                vec![Placeholder; 3],
                vec![Placeholder; 3],
            )?
        };
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let condition_region = builder.import_region(loop_condition.entry_region_ref());
        let body_region = builder.import_region(loop_body.entry_region_ref());
        let inputs = state_types.iter().map(|r#type| builder.add_input(r#type.clone().into())).collect::<Vec<_>>();
        let vector = builder.add_instruction(
            Operation::While(WhileOperation::new()),
            vec![condition_region, body_region],
            inputs,
            None,
        )?[2];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![vector], vec![Placeholder; 3], vec![Placeholder])?;
        let module = program.to_rendered_mlir(
            "main",
            &LoweringOptions::new()
                .without_pruning()
                .with_input_types(&state_types.to_vec())
                .with_output_types(&vec![vector_type.clone()])
                .without_boundary_shardings()
                .with_exact_input_shardings(vec![
                    Some(scalar_sharding.clone()),
                    Some(scalar_sharding),
                    Some(vector_sharding.clone()),
                ])
                .with_exact_output_shardings(vec![Some(vector_sharding)]),
        )?;
        let values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let prints = PrintCapture::new();
        let outputs = execute_on_two_devices(
            client,
            &mesh,
            &module,
            &[(&scalar_type, None, &[0.0]), (&scalar_type, None, &[2.0]), (&vector_type, None, &values)],
            Some(&prints),
        );
        let lines = prints.take_lines();
        assert_eq!(outputs?, vec![vec![vec![1.0, 2.0, 3.0, 4.0]], vec![vec![5.0, 6.0, 7.0, 8.0]]]);
        assert_eq!(lines, vec!["condition: 0.0", "body: 1.0", "condition: 1.0", "body: 2.0", "condition: 2.0"]);
        Ok(())
    }

    #[test]
    fn test_while_operation_lower_execution_batched_under_eager_parent() -> Result<(), Error> {
        // Batching over eager array IR values threads the batch extent through the loop state, so the batched loop that
        // eager dispatch compiles returns that first-class dimension, which eager dispatch rebuilds on the host.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build()?;
        let value = |dimensions: &[usize], values: &[f32]| {
            Value::Array(replicated_array(&session, &mesh, DataType::F32, dimensions, &values_to_bytes(values)))
        };
        let read = |value: Value| {
            let array = program_array(&value);
            (array.shape().dimensions().to_vec(), read_first_shard::<f32>(client, array))
        };
        let (state, limit) = batch(
            |(state, limit)| {
                r#while(
                    |(state, limit)| state.less_than(&limit),
                    |(state, limit)| Ok((state.add(&state)?, limit)),
                    (state, limit),
                    WhileOptions::new(),
                )
            },
            (value(&[3], &[1.0, 1.0, 1.0]), value(&[3], &[1.0, 8.0, 20.0])),
            (BatchAxis::new(0), BatchAxis::new(0)),
            (BatchAxis::new(0), BatchAxis::new(0)),
            None,
        )?;
        assert_eq!(read(state), (vec![3], vec![1.0, 8.0, 32.0]));
        assert_eq!(read(limit), (vec![3], vec![1.0, 8.0, 20.0]));
        Ok(())
    }

    #[test]
    fn test_while_operation_lower_execution_decode_loop_matches_reference_backend() {
        // A compiled `While` loop maintains `DynamicUpdateSlice` key and value caches with composed masked attention,
        // an MLP gated by `tanh` and `logistic`, and greedy `argmax` sampling.
        assert_decode_loop_matches_reference_backend(DecodeSampling::Greedy, DecodeAttention::Composed);
    }

    #[test]
    fn test_while_operation_lower_execution_decode_loop_with_top_k_sampling_matches_reference_backend() {
        // Like the greedy loop, but tokens are selected with `top_k` and a categorical draw from the ThreeFry generator
        // state threaded through the loop carry. This exercises `RngBitGenerator` inside a compiled `While` region
        // with bit-exact token parity across backends.
        assert_decode_loop_matches_reference_backend(DecodeSampling::TopK, DecodeAttention::Composed);
    }

    #[test]
    fn test_while_operation_lower_execution_decode_loop_with_custom_call_attention_matches_reference_backend() {
        // The attention body is swapped for a registered XLA FFI custom call kernel, which exercises `custom_call`
        // inside a compiled `While` region against the composed eager reference.
        assert_decode_loop_matches_reference_backend(DecodeSampling::Greedy, DecodeAttention::CustomCall);
    }
}
