//! Loop boundaries in a traced kernel. A staged loop receives every binding mentioned in its source, including bindings
//! used only in an inactive specialization. The actual predicate and body determine which values must cross the region
//! boundary. Keeping unused references there would make them escape their original region.
//!
//! [Partially unrolled loops](KernelContextExtension::unrolled_for_loop) and
//! [windowed pipelines](KernelContextExtension::tile_pipeline_loop) trace a fixed number of steps in a nested region
//! and a shorter final group if needed. A pipeline drains all pending copies before the next window starts.

use std::collections::VecDeque;
use std::ops::Range;

use ryft_core::macros::check_count;
use ryft_core::{
    AddOperation, Array, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayOperation, ArrayReferenceTransform,
    ArrayType, Context, FlatProgram, MulOperation, NestedTracingContext, ProgramError, ReferenceAccessMode,
    ReferenceIdentity, ReferenceRead, ReferenceReadOperation, ReferenceView, StagingContext, Tracer, TypeError, Typed,
    WhileOperation,
};

use crate::memory::{AsyncCopyOperation, ScratchOperation, WaitOperation};

use super::{
    KernelContextExtension, KernelReferenceTarget, StaticReference, bind_scratch, charge_unrolled_iterations,
    validate_kernel_tracer, validate_tile_shape,
};

/// Checks both endpoints before tracing a loop, even when grouping makes the loop counter itself smaller.
pub(super) fn range_bounds(range: &Range<usize>) -> Result<(i64, i64), ProgramError> {
    let start = i64::try_from(range.start)
        .map_err(|_| TypeError::invalid("kernel range start exceeds the signed 64-bit index domain"))?;
    let end = i64::try_from(range.end)
        .map_err(|_| TypeError::invalid("kernel range end exceeds the signed 64-bit index domain"))?;
    Ok((start, end))
}

/// Binds a traced loop over the state needed by either region, returning results in the original state order. An
/// unchanged carry with no other use stays in the parent context. Tracing and its effects happen only once.
pub(super) fn bind_loop<C>(
    context: &C,
    operation: WhileOperation<ArrayIrType>,
    mut state: Vec<C::Value>,
    condition: FlatProgram<C>,
    body: FlatProgram<C>,
) -> Result<Vec<C::Value>, ProgramError>
where
    C: StagingContext<Type = ArrayIrType, Constant = ArrayIrValue<Array>>,
    C::Operation: From<ArrayIrOperation<Array>>,
{
    // Validate the complete state first. An omitted slot still needs to belong to this trace, even though binding the
    // compacted loop below will never see it.
    for input in &state {
        validate_kernel_tracer(context, input).map_err(|error| context.error(error))?;
    }
    let types = state.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
    operation
        .validate_application(&types, condition.entry_region_ref(), body.entry_region_ref())
        .map_err(|error| context.error(error))?;

    // Inner loops have already been bound. Prune the shared input boundary of nested conditions now so that an unused
    // branch input cannot keep a loop input alive.
    let condition = condition.into_pruned()?;
    let body = body.into_pruned()?;
    let operation = ArrayIrOperation::<Array>::While(operation);

    let mut kept = body
        .input_ids()
        .iter()
        .zip(body.output_ids())
        .map(|(input, output)| input != output)
        .collect::<Vec<_>>();

    if kept.contains(&false) {
        // Start with the changed slots, whose incoming values are needed even if the body simply overwrites them,
        // because the loop can run zero times. Ask the program for the other inputs needed by their updates, the
        // predicate, observable effects, deferred work and constant types. Counting forwarded outputs here would keep
        // every unused carry alive.
        let updates = body
            .output_ids()
            .iter()
            .zip(&kept)
            .filter_map(|(&id, &keep)| keep.then_some(id))
            .collect::<Vec<_>>();

        let (_, body_inputs) = body.clone().into_filtered(body.input_ids(), &updates, &[])?;
        let (_, condition_inputs) =
            condition.clone().into_filtered(condition.input_ids(), condition.output_ids(), &[])?;

        for index in body_inputs.into_iter().chain(condition_inputs) {
            kept[index] = true;
        }
    }

    if !kept.contains(&false) {
        let outputs = context.bind(operation, vec![condition, body], &state)?;
        check_count!("output", outputs, state.len(), ProgramError);
        return Ok(outputs);
    }

    let indices = kept.iter().enumerate().filter_map(|(index, &keep)| keep.then_some(index)).collect::<Vec<_>>();
    let inputs = indices.iter().map(|&index| state[index].clone()).collect::<Vec<_>>();
    let condition = condition.with_boundary(&indices, &[0])?;
    let body = body.with_boundary(&indices, &indices)?;

    let outputs = context.bind(operation, vec![condition, body], &inputs)?;
    check_count!("output", outputs, indices.len(), ProgramError);

    for (index, value) in indices.into_iter().zip(outputs) {
        state[index] = value;
    }

    Ok(state)
}

/// Traces consecutive steps with the original range's absolute indices and checks each intermediate state.
pub(super) fn unrolled_for_loop<C, F>(
    context: &C,
    range: Range<usize>,
    factor: usize,
    inputs: Vec<C::Value>,
    mut function: F,
) -> Result<Vec<C::Value>, ProgramError>
where
    C: StagingContext<Type = ArrayIrType, Constant = ArrayIrValue<Array>>,
    C::Operation: From<ArrayIrOperation<Array>>,
    F: FnMut(
        Tracer<NestedTracingContext<C>>,
        Vec<Tracer<NestedTracingContext<C>>>,
    ) -> Result<Vec<Tracer<NestedTracingContext<C>>>, ProgramError>,
{
    if factor == 0 {
        return Err(TypeError::invalid("kernel loop unroll factor must be positive").into());
    }

    range_bounds(&range)?;

    for input in &inputs {
        validate_kernel_tracer(context, input)?;
    }

    grouped_loop(context, range.len(), factor, inputs, |base, length, mut state| {
        let nested = base.context();
        let signature = carry_signature(nested, &state)?;
        for offset in 0..length {
            let index = step_index(&base, range.start + offset)?;
            state = function(index, state)?;
            validate_carries(nested, &state, &signature, "kernel unrolled loop")?;
        }
        Ok(state)
    })
}

/// Stage a finite sequence of static selections in the enclosing region.
pub(super) fn tile_pipeline<C: StagingContext<Type = ArrayIrType>>(
    context: &C,
    source: &impl KernelReferenceTarget<C::Value>,
    maximum_tiles: usize,
    stages: usize,
    consume: impl FnMut(usize, C::Value) -> Result<(), ProgramError>,
) -> Result<(), ProgramError>
where
    C::Operation: From<ScratchOperation>
        + From<AsyncCopyOperation>
        + From<WaitOperation>
        + From<ReferenceReadOperation<ArrayType, ArrayIrType, ArrayReferenceTransform>>,
{
    let reference = pipeline_source(context, source, maximum_tiles, stages)?;
    let count = reference.dimensions[0];
    if count == 0 {
        return Ok(());
    }

    charge_unrolled_iterations(count)?;

    let tile = ArrayType::new_static(reference.referent.data_type(), reference.dimensions[1..].to_vec());
    let source = reference.into_view()?;

    pipeline_window(
        context,
        tile,
        count,
        stages,
        |index, slot| Ok((index, context.async_copy(&source.clone().index(0, index)?, slot)?)),
        consume,
    )
}

/// A bounded loop carries only the user's state and the immutable source. The full-window loop and optional shorter
/// last window have different bodies. Each drains before leaving its own region.
pub(super) fn tile_pipeline_loop<C, F>(
    context: &C,
    source: &impl KernelReferenceTarget<C::Value>,
    maximum_tiles: usize,
    window: usize,
    stages: usize,
    mut inputs: Vec<C::Value>,
    mut consume: F,
) -> Result<Vec<C::Value>, ProgramError>
where
    C: StagingContext<Type = ArrayIrType, Constant = ArrayIrValue<Array>>,
    C::Operation: From<ArrayIrOperation<Array>>
        + From<ScratchOperation>
        + From<AsyncCopyOperation>
        + From<WaitOperation>
        + From<ReferenceReadOperation<ArrayType, ArrayIrType, ArrayReferenceTransform>>,
    F: FnMut(
        Tracer<NestedTracingContext<C>>,
        Tracer<NestedTracingContext<C>>,
        Vec<Tracer<NestedTracingContext<C>>>,
    ) -> Result<Vec<Tracer<NestedTracingContext<C>>>, ProgramError>,
{
    if window == 0 {
        return Err(TypeError::invalid("kernel tile pipelines require a positive window size").into());
    }

    let reference = pipeline_source(context, source, maximum_tiles, stages)?;

    for input in &inputs {
        validate_kernel_tracer(context, input)?;
    }

    let count = reference.dimensions[0];
    if count == 0 {
        return Ok(inputs);
    }

    let tile = ArrayType::new_static(reference.referent.data_type(), reference.dimensions[1..].to_vec());
    inputs.push(reference.root.clone());
    let mut outputs = grouped_loop(context, count, window, inputs, |base, length, mut state| {
        let nested = base.context();
        let root = state.pop().unwrap();
        let signature = carry_signature(nested, &state)?;
        let mut source = ReferenceView::new(root.clone())?;
        for transform in &reference.transforms {
            source = source.with_bound_transform(transform.clone(), vec![])?;
        }

        pipeline_window(
            nested,
            tile.clone(),
            length,
            stages,
            |offset, slot: &Tracer<NestedTracingContext<C>>| {
                let index = step_index(&base, offset)?;
                let token = nested.async_copy(&source.clone().dynamic_index(0, &index)?, slot)?;
                Ok((index, token))
            },
            |index, value| {
                state = consume(index, value, std::mem::take(&mut state))?;
                validate_carries(nested, &state, &signature, "kernel tile pipeline")
            },
        )?;

        state.push(root);
        Ok(state)
    })?;

    outputs.pop();

    Ok(outputs)
}

/// Stages one loop for complete groups and optionally a single iteration for the tail. Both use absolute group
/// numbers, so multiplying by the width gives the first step of each group. The width and all step indices fit
/// the checked range or leading tile extent. An empty range traces one step under a false predicate.
fn grouped_loop<C>(
    context: &C,
    count: usize,
    factor: usize,
    mut inputs: Vec<C::Value>,
    mut group: impl FnMut(
        Tracer<NestedTracingContext<C>>,
        usize,
        Vec<Tracer<NestedTracingContext<C>>>,
    ) -> Result<Vec<Tracer<NestedTracingContext<C>>>, ProgramError>,
) -> Result<Vec<C::Value>, ProgramError>
where
    C: StagingContext<Type = ArrayIrType, Constant = ArrayIrValue<Array>>,
    C::Operation: From<ArrayIrOperation<Array>>,
{
    let width = factor.min(count.max(1));
    let full = count / width;
    let tail = count % width;
    charge_unrolled_iterations(width + tail)?;

    for (range, length) in [(0..full, width), (full..count.div_ceil(width), tail)] {
        if length == 0 {
            continue;
        }

        inputs = context.for_loop(range, inputs, |step, state| {
            let base = if width == 1 {
                step
            } else {
                let nested = step.context();
                let width = nested.lift(ArrayIrValue::Array(Array::scalar(width as i64)?))?;
                let multiply = ArrayIrOperation::Array(ArrayOperation::Mul(MulOperation::new()));
                nested.bind(multiply, vec![], &[step.clone(), width])?.remove(0)
            };
            group(base, length, state)
        })?;
    }
    Ok(inputs)
}

/// Returns the absolute scalar index for one step, without staging an addition for an offset of zero.
fn step_index<C>(base: &Tracer<C>, offset: usize) -> Result<Tracer<C>, ProgramError>
where
    C: StagingContext<Type = ArrayIrType, Constant = ArrayIrValue<Array>>,
    C::Operation: From<ArrayIrOperation<Array>>,
{
    if offset == 0 {
        return Ok(base.clone());
    }

    let context = base.context();
    let offset = context.lift(ArrayIrValue::Array(Array::scalar(offset as i64)?))?;
    let add = ArrayIrOperation::from(AddOperation::new());
    Ok(context.bind(add, vec![], &[base.clone(), offset])?.remove(0))
}

/// Records the expected types and reference identities in this group's nested context.
fn carry_signature<C: StagingContext<Type = ArrayIrType>>(
    context: &C,
    state: &[C::Value],
) -> Result<Vec<(ArrayIrType, Option<ReferenceIdentity>)>, ProgramError> {
    state
        .iter()
        .map(|input| Ok((input.r#type().into_owned(), context.reference_identity(input)?)))
        .collect()
}

/// Checks each step because two successive exchanges of equally typed references could cancel at a group boundary.
fn validate_carries<C: StagingContext<Type = ArrayIrType>>(
    context: &C,
    state: &[C::Value],
    signature: &[(ArrayIrType, Option<ReferenceIdentity>)],
    name: &'static str,
) -> Result<(), ProgramError> {
    check_count!("output", state, signature.len(), ProgramError);
    for (output, (expected, identity)) in state.iter().zip(signature) {
        validate_kernel_tracer(context, output)?;
        if output.r#type().as_ref() != expected {
            return Err(TypeError::invalid(format!("{name} carry changed type")).into());
        }
        if identity.is_some() && context.reference_identity(output)? != *identity {
            return Err(TypeError::invalid(format!("{name} carry changed reference identity")).into());
        }
    }
    Ok(())
}

/// Resolve and validate the source before charging the unroll budget or emitting any scratch allocation.
fn pipeline_source<'o, C: StagingContext<Type = ArrayIrType>>(
    context: &C,
    source: &'o impl KernelReferenceTarget<C::Value>,
    maximum_tiles: usize,
    stages: usize,
) -> Result<StaticReference<'o, C::Value>, ProgramError> {
    if stages == 0 {
        return Err(TypeError::invalid("kernel tile pipelines require a positive stage count").into());
    }

    let reference = StaticReference::new(source, ReferenceAccessMode::Read)?;

    validate_kernel_tracer(context, reference.root)?;

    if !reference.bindings.is_empty() {
        return Err(TypeError::invalid("kernel tile pipelines require a static source view").into());
    }

    validate_tile_shape(&reference.referent)?;

    let Some(&count) = reference.dimensions.first() else {
        return Err(TypeError::invalid("kernel tile pipelines require a leading tile axis").into());
    };

    if count > maximum_tiles {
        return Err(TypeError::invalid(format!(
            "kernel tile pipeline requires {count} tiles but its bound is {maximum_tiles}",
        ))
        .into());
    }

    Ok(reference)
}

/// Allocate the private slots before issuing the first group of copies. Each slot holds exactly one pending generation.
/// Only the oldest generation can be consumed, and only its slot can be reused after the consumer returns. The last
/// iterations retire every remaining token without issuing another copy.
fn pipeline_window<C: StagingContext<Type = ArrayIrType>, I>(
    context: &C,
    tile: ArrayType,
    count: usize,
    stages: usize,
    mut issue: impl FnMut(usize, &C::Value) -> Result<(I, C::Value), ProgramError>,
    mut consume: impl FnMut(I, C::Value) -> Result<(), ProgramError>,
) -> Result<(), ProgramError>
where
    C::Operation: From<ScratchOperation>
        + From<WaitOperation>
        + From<ReferenceReadOperation<ArrayType, ArrayIrType, ArrayReferenceTransform>>,
{
    let depth = stages.min(count);
    let slots = (0..depth).map(|_| bind_scratch(context, tile.clone(), 16)).collect::<Result<Vec<_>, _>>()?;
    let mut pending = VecDeque::with_capacity(depth);

    for (index, slot) in slots.into_iter().enumerate() {
        let (position, token) = issue(index, &slot)?;
        pending.push_back((slot, position, token));
    }

    let mut next = depth;
    while let Some((slot, position, token)) = pending.pop_front() {
        context.wait(&token)?;
        consume(position, slot.read()?)?;
        if next < count {
            let (position, token) = issue(next, &slot)?;
            pending.push_back((slot, position, token));
            next += 1;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{AssertOperation, AssertionError, DataType, ReferenceType, ReferenceWrite, WHILE_OPERATION_NAME};

    use crate::authoring::tests::{TestContext, copy_call};
    use crate::authoring::{kernel_unroll_iteration, with_kernel_unroll_budget};
    use crate::calls::{KernelCallOperation, KernelDefinition, KernelParameter};
    use crate::grids::Grid;
    use crate::initialization::KernelInitializationError;
    use crate::operations::KernelOperation;
    use crate::validation::KernelParameterAccess;

    use super::*;

    #[test]
    fn test_bind_loop() {
        // Input 0 also supplies a different output, input 1 is wholly unused, input 2 is used only in the predicate and
        // input 3 is overwritten in every iteration. Only input 1 can bypass the loop.
        let types = vec![ArrayIrType::Array(ArrayType::scalar(DataType::Boolean)); 4];
        let (_, program) = TestContext::trace(
            |inputs: Vec<_>| {
                let context = inputs[0].context().clone();
                let (_, condition) =
                    NestedTracingContext::trace(context.clone(), |state: Vec<_>| Ok(state[2].clone()), types.clone())?;
                let (_, body) = NestedTracingContext::trace(
                    context.clone(),
                    |mut state: Vec<_>| {
                        state[3] = state[0].clone();
                        Ok(state)
                    },
                    types.clone(),
                )?;

                let operation = WhileOperation::new().with_iteration_bound(1)?;
                bind_loop(&context, operation, inputs, condition, body)
            },
            types.clone(),
        )
        .unwrap();

        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:bool[], %1:bool[], %2:bool[], %3:bool[] .
                let %4:bool[], %5:bool[], %6:bool[] = while [iteration_bound=1] %0 %2 %3 [
                    condition={
                        lambda %0:bool[], %1:bool[], %2:bool[] .
                        in (%1)
                    },
                    body={
                        lambda %0:bool[], %1:bool[], %2:bool[] .
                        in (%0, %1, %0)
                    },
                ]
                in (%4, %1, %5, %6)"
            },
        );

        let yes = ArrayIrValue::Array(Array::scalar(true).unwrap());
        let no = ArrayIrValue::Array(Array::scalar(false).unwrap());
        let initial = vec![yes.clone(), no.clone(), no.clone(), no.clone()];
        assert_eq!(program.interpret(initial.clone()), Ok(initial));
        assert_eq!(
            program.interpret(vec![yes.clone(), no.clone(), yes.clone(), no.clone()]),
            Ok(vec![yes.clone(), no, yes.clone(), yes]),
        );
    }

    #[test]
    fn test_bind_loop_preserves_ordered_checks() {
        // The assertion is the only consumer of input 0. Its check must survive even if no body output changes.
        let (_, program) = TestContext::trace(
            |inputs: Vec<_>| {
                let context = inputs[0].context().clone();
                context.for_loop(0..1, inputs, |index, state| {
                    index.context().bind(AssertOperation::<ArrayIrType>::new("first"), vec![], &state[..1])?;
                    Ok(state)
                })
            },
            vec![ArrayIrType::Array(ArrayType::scalar(DataType::Boolean)); 2],
        )
        .unwrap();

        assert_eq!(
            program.to_string(),
            indoc! {r#"
                lambda %0:bool[], %1:bool[] .
                let %2:i64[] = const 0
                    %3:i64[], %4:bool[] = while [iteration_bound=1] %2 %0 [
                        condition={
                            lambda %0:i64[], %1:bool[] .
                            let %2:i64[] = const 1
                                %3:bool[] = compare [direction=LessThan] %0 %2
                            in (%3)
                        },
                        body={
                            lambda %0:i64[], %1:bool[] .
                            let %2:i64[] = const 1
                                () = assert [message="first", labels=[]] %1
                                %3:i64[] = add %0 %2
                            in (%3, %1)
                        },
                    ]
                in (%4, %1)"#
            },
        );

        let yes = ArrayIrValue::Array(Array::scalar(true).unwrap());
        let no = ArrayIrValue::Array(Array::scalar(false).unwrap());
        assert_eq!(program.interpret(vec![yes.clone(), no.clone()]), Ok(vec![yes.clone(), no.clone()]));

        let error = program.interpret(vec![no, yes]).unwrap_err();
        assert_eq!(
            error.downcast_custom::<AssertionError>(),
            Some(&AssertionError::Failed { message: "first".to_owned(), observations: vec![] }),
        );
    }

    #[test]
    fn test_bind_loop_rejects_invalid_signature() {
        // A truncated output list could otherwise be hidden by the zip of body inputs with outputs.
        let context = TestContext::new();
        let value = context.input(ArrayIrType::Array(ArrayType::scalar(DataType::I64)));
        assert_eq!(
            context.for_loop(0..0, vec![value], |_, _| Ok(vec![])).unwrap_err(),
            ProgramError::Type(TypeError::invalid(format!(
                "`{WHILE_OPERATION_NAME}` body output type signature mismatch: expected [i64[], i64[]] but got [i64[]]",
            ))),
        );
        assert!(context.builder().borrow().instructions().is_empty());
    }

    #[test]
    fn test_bind_loop_rejects_forwarded_foreign_tracer() {
        let context = TestContext::new();
        let foreign = TestContext::new().input(ArrayIrType::Array(ArrayType::scalar(DataType::I64)));
        assert_eq!(
            context.for_loop(0..2, vec![foreign], |_, state| Ok(state)).unwrap_err(),
            ProgramError::MismatchedProgramBuilders,
        );
        assert!(context.builder().borrow().instructions().is_empty());
    }

    #[test]
    fn test_unrolled_for_loop_short_ranges() {
        // Charge the actual number of traced steps, including the one checked step for a zero-trip loop.
        for (range, factor, traced, result) in [(3..3, 2, 1, 8i64), (3..5, usize::MAX, 2, 4), (0..5, 1, 1, 4)] {
            let mut calls = 0;
            let (_, program) = TestContext::trace(
                |inputs: Vec<_>| {
                    let context = inputs[0].context().clone();
                    with_kernel_unroll_budget(|| {
                        charge_unrolled_iterations(1024 - traced)?;
                        context.unrolled_for_loop(range, factor, inputs, |index, _| {
                            calls += 1;
                            Ok(vec![index])
                        })
                    })
                },
                vec![ArrayIrType::Array(ArrayType::scalar(DataType::I64))],
            )
            .unwrap();
            assert_eq!(calls, traced);
            let input = ArrayIrValue::Array(Array::scalar(8i64).unwrap());
            assert_eq!(program.interpret(vec![input]), Ok(vec![ArrayIrValue::Array(Array::scalar(result).unwrap())]));
        }
    }

    #[test]
    fn test_unrolled_for_loop_limits() {
        let context = TestContext::new();
        let unreachable = |_, _| panic!("the loop body must not run before validation");
        with_kernel_unroll_budget(|| {
            assert_eq!(
                context.unrolled_for_loop(0..0, 0, vec![], unreachable),
                Err(ProgramError::Type(TypeError::invalid("kernel loop unroll factor must be positive"))),
            );

            if let Some(overflow) = (i64::MAX as usize).checked_add(1) {
                assert_eq!(
                    context.unrolled_for_loop(0..overflow, 2, vec![], unreachable),
                    Err(ProgramError::Type(TypeError::invalid(
                        "kernel range end exceeds the signed 64-bit index domain",
                    ))),
                );
            }

            // Reserving a full body and its tail needs 1,025 slots. Failure must leave the entire budget available.
            assert_eq!(
                context.unrolled_for_loop(0..1025, 1024, vec![], unreachable),
                Err(ProgramError::Type(TypeError::invalid(
                    "kernel definition exceeds the limit of `1024` unrolled iterations",
                ))),
            );
            charge_unrolled_iterations(1024).unwrap();
        });
        assert!(context.builder().borrow().instructions().is_empty());
    }

    #[test]
    fn test_unrolled_for_loop_carries() {
        let context = TestContext::new();
        let reference = ReferenceType::new(ArrayType::scalar(DataType::I64));
        let left = context.input(reference.clone().into());
        let right = context.input(reference.into());
        let initial = context.input(ArrayType::scalar(DataType::I32).into());

        with_kernel_unroll_budget(|| {
            let mut calls = 0;
            let result = context.unrolled_for_loop(0..2, 2, vec![left, right], |_, mut state| {
                calls += 1;
                state.swap(0, 1);
                Ok(state)
            });
            assert_eq!(calls, 1);
            assert_eq!(
                result,
                Err(ProgramError::Type(TypeError::invalid("kernel unrolled loop carry changed reference identity"))),
            );
            assert_eq!(
                context.unrolled_for_loop(0..2, 2, vec![initial.clone()], |index, _| Ok(vec![index])),
                Err(ProgramError::Type(TypeError::invalid("kernel unrolled loop carry changed type"))),
            );

            // An empty range still checks one step, even with the largest possible factor.
            assert_eq!(
                context.unrolled_for_loop(3..3, usize::MAX, vec![initial.clone()], |_, _| Ok(vec![])),
                Err(ProgramError::InvalidOutputCount { expected: 1, actual: 0 }),
            );
            let foreign = NestedTracingContext::new(context.clone()).input(ArrayType::scalar(DataType::I32).into());
            assert_eq!(
                context.unrolled_for_loop(0..2, 2, vec![initial], |_, _| Ok(vec![foreign.clone()])),
                Err(ProgramError::MismatchedProgramBuilders),
            );
        });
        assert!(context.builder().borrow().instructions().is_empty());
    }

    #[test]
    fn test_tile_pipeline() {
        // The third copy reuses the first slot only after its read and the consumer's write.
        let operation = copy_call(ArrayType::new_static(DataType::I32, [3]));
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let output = ReferenceView::new(references[1].clone())?;
            references[0]
                .context()
                .tile_pipeline(&references[0], 3, |index, tile| output.clone().index(0, index)?.write(&tile))
        })
        .unwrap();

        assert_eq!(
            definition.body().to_string(),
            indoc! {"
                lambda %0:ref<i32[3]>, %1:ref<i32[3]> .
                let %2:ref<i32[]> = scratch [alignment=16]
                    %3:ref<i32[]> = scratch [alignment=16]
                    %4:ref<token[]> = async_copy [source_transforms=[index(axis=0, index=0)]] %0 %2
                    %5:ref<token[]> = async_copy [source_transforms=[index(axis=0, index=1)]] %0 %3
                    () = wait %4
                    %6:i32[] = reference_read %2
                    () = reference_write [transforms=[index(axis=0, index=0)]] %1 %6
                    %7:ref<token[]> = async_copy [source_transforms=[index(axis=0, index=2)]] %0 %2
                    () = wait %5
                    %8:i32[] = reference_read %3
                    () = reference_write [transforms=[index(axis=0, index=1)]] %1 %8
                    () = wait %7
                    %9:i32[] = reference_read %2
                    () = reference_write [transforms=[index(axis=0, index=2)]] %1 %9
                in ()"
            },
        );

        let input = Array::vector(vec![13i32, 17, 23]).unwrap();
        assert_eq!(definition.interpret(vec![input.clone()], 1), Ok(vec![input]));
    }

    #[test]
    fn test_tile_pipeline_loop_index() {
        let rows = ReferenceType::new(ArrayType::new_static(DataType::I32, [4]));
        let (_, program) = TestContext::trace(
            |inputs: Vec<_>| {
                let source = &inputs[0];
                with_kernel_unroll_budget(|| {
                    source.context().tile_pipeline_loop(source, 4, 1, 1, vec![], |_, _, state| Ok(state))
                })
            },
            vec![ArrayIrType::Reference(rows)],
        )
        .unwrap();

        // With one tile per window the original induction value selects the tile directly.
        let (id, copy) = program
            .entry_region_ref()
            .instructions_in_closure()
            .find(|(_, instruction)| matches!(instruction.operation(), KernelOperation::AsyncCopy(_)))
            .unwrap();
        assert_eq!(copy.inputs()[2], program.region(id.region()).unwrap().input_ids()[0]);
    }

    #[test]
    fn test_tile_pipeline_loop() {
        let context = TestContext::new();
        let rows = ReferenceType::new(ArrayType::new_static(DataType::I32, [2]));
        let source = context.input(rows.clone().into());
        let left = context.input(rows.clone().into());
        let right = context.input(rows.into());
        let mut calls = 0;

        let result = with_kernel_unroll_budget(|| {
            context.tile_pipeline_loop(&source, 2, 2, 2, vec![left, right], |_, _, mut state| {
                calls += 1;
                state.swap(0, 1);
                Ok(state)
            })
        });

        assert_eq!(calls, 1);
        assert_eq!(
            result,
            Err(ProgramError::Type(TypeError::invalid("kernel tile pipeline carry changed reference identity"))),
        );

        let initial = context.input(ArrayType::scalar(DataType::I32).into());
        let result = with_kernel_unroll_budget(|| {
            context.tile_pipeline_loop(&source, 2, 2, 1, vec![initial], |index, _, _| Ok(vec![index]))
        });
        assert_eq!(result, Err(ProgramError::Type(TypeError::invalid("kernel tile pipeline carry changed type"))));

        let empty = context.input(ReferenceType::new(ArrayType::new_static(DataType::I32, [0])).into());
        let foreign = TestContext::new().input(ArrayType::scalar(DataType::I32).into());
        assert_eq!(
            context.tile_pipeline_loop(&empty, 0, 1, 1, vec![foreign], |_, _, _| unreachable!()),
            Err(ProgramError::MismatchedProgramBuilders),
        );
    }

    #[test]
    fn test_tile_pipeline_validation() {
        let context = TestContext::new();
        let input =
            |shape: &[usize]| context.input(ReferenceType::new(ArrayType::new_static(DataType::I32, shape)).into());
        let scalar = input(&[]);
        let rows = input(&[2, 3]);
        let index = context.input(ArrayType::scalar(DataType::I32).into());
        let selected = ReferenceView::new(rows.clone()).unwrap().dynamic_index(0, &index).unwrap();
        let consume = |_, _| panic!("invalid or empty pipeline reached the consumer");
        with_kernel_unroll_budget(|| {
            assert_eq!(
                context.tile_pipeline(&scalar, 2, consume),
                Err(ProgramError::Type(TypeError::invalid("kernel tile pipelines require a leading tile axis"))),
            );
            assert_eq!(
                context.tile_pipeline(&selected, 3, consume),
                Err(ProgramError::Type(TypeError::invalid("kernel tile pipelines require a static source view"))),
            );

            context.tile_pipeline(&input(&[0, 3]), 0, consume).unwrap();
            assert_eq!(
                context.tile_pipeline_with_stages(&rows, 2, 0, consume),
                Err(ProgramError::Type(TypeError::invalid("kernel tile pipelines require a positive stage count"))),
            );

            // One enclosing unrolled iteration leaves fewer than 1,024 slots. Fail before the first allocation.
            kernel_unroll_iteration().unwrap();
            assert_eq!(
                context.tile_pipeline(&input(&[1024]), 1024, consume),
                Err(ProgramError::Type(TypeError::invalid(
                    "kernel definition exceeds the limit of `1024` unrolled iterations",
                ))),
            );

            kernel_unroll_iteration().unwrap();
        });
        assert!(context.builder().borrow().instructions().is_empty());
    }

    #[test]
    fn test_tile_pipeline_pending_source() {
        // An explicit tracer can retain another view of a read-write source. The current row is available after its
        // wait. The next row still belongs to a pending copy, even when reached through a separate view.
        let vector = ArrayType::new_static(DataType::I32, [3]);
        let state = KernelParameter::whole_array(vector, KernelParameterAccess::ReadWrite).unwrap();
        let operation = KernelCallOperation::new(Grid::empty(), vec![state]).unwrap();
        let update = |offset: usize| -> KernelDefinition {
            KernelDefinition::trace(operation.clone(), |(references, _)| {
                let source = &references[0];
                let alias = ReferenceView::new(source.clone())?;
                source
                    .context()
                    .tile_pipeline(source, 3, |index, tile| alias.clone().index(0, (index + offset) % 3)?.write(&tile))
            })
            .unwrap()
        };

        let state = Array::vector(vec![11i32, 13, 17]).unwrap();
        assert_eq!(update(0).interpret(vec![state.clone()], 1), Ok(vec![state]));
        assert!(matches!(update(1).verify(), Err(KernelInitializationError::PendingCopyAccess { .. })));
    }
}
