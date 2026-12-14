//! Loop boundaries in a traced kernel. A staged loop receives every binding mentioned in its source, including bindings
//! used only in an inactive specialization. The actual predicate and body determine which values must cross the region
//! boundary. Keeping unused references there would make them escape their original region.

use ryft_core::macros::check_count;
use ryft_core::{
    Array, ArrayIrOperation, ArrayIrType, ArrayIrValue, FlatProgram, ProgramError, StagingContext, Typed,
    WhileOperation,
};

use super::validate_kernel_tracer;

/// Binds a traced loop over the state needed by either region, returning results in the original state order.
/// An unchanged carry with no other use stays in the parent context. Tracing and its effects happen only once.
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
    // Validate the complete state first. An omitted slot still needs to belong to this trace, even though
    // binding the compacted loop below will never see it.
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
        // predicate, observable effects, deferred work and constant types. Counting forwarded outputs here would
        // keep every unused carry alive.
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

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        ArrayType, AssertOperation, AssertionError, Context, DataType, NestedTracingContext, TypeError,
        WHILE_OPERATION_NAME,
    };

    use crate::authoring::KernelContextExtension;
    use crate::authoring::tests::TestContext;

    use super::*;

    #[test]
    fn test_bind_loop() {
        // Input 0 also supplies a different output, input 1 is wholly unused, input 2 is used only in
        // the predicate and input 3 is overwritten in every iteration. Only input 1 can bypass the loop.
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
}
