// ANCHOR: step
/// Computes the loss of `model` and returns it together with the model after
/// one step of gradient descent, in any context that can compute gradients.
fn train_step<A, C>(
    context: &C,
    model: Mlp<A>,
    inputs: &A,
    targets: &A,
    learning_rate: &A,
) -> Result<(A, Mlp<A>), DifferentiationError>
where
    A: ArrayOperations<Type = C::Type>,
    C: Context<Value = A>
        + ReverseModeDifferentiate<
            Operation: OperationProvider<
                C::Type,
                ReferenceNewOperation<
                    <C::Type as ReferenceMemberType>::Referent,
                    C::Type,
                >,
                Operation = C::Operation,
            > + OperationProvider<
                C::Type,
                ReferenceFreezeOperation<
                    <C::Type as ReferenceMemberType>::Referent,
                    C::Type,
                >,
                Operation = C::Operation,
            > + OperationProvider<
                C::Type,
                OneOperation<C::Type>,
                Operation = C::Operation,
            >,
        > + Zero<A>,
    LinearizationTracer<C>: ArrayOperations,
    <PartialEvaluationContext<C> as Domain>::Operation:
        DifferentiableOperation<PartialEvaluationContext<C>>,
{
    // Compute the loss and its gradients with respect to the model. The
    // closure receives tracers in place of `A`, and `loss` runs on them.
    let (loss, gradients) = differentiate_at(model.clone())
        .in_context(context)
        .with_captures((inputs.clone(), targets.clone()))
        .value_and_gradient(|model, (inputs, targets)| {
            loss(&model, &inputs, &targets)
        })?;

    // Move every parameter against its gradient.
    let model = Parameterwise::from(model)
        - Parameterwise::from(gradients) * learning_rate.clone();

    Ok((loss, model.into_inner()))
}
// ANCHOR_END: step
