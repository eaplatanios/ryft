// ANCHOR: imports
use ryft::{
    Array, ArrayOperations, DifferentiationError, DotDimensionNumbers,
    Parameter, Parameterized, Parameterwise, ProgramError, ReductionKind,
    differentiate_at,
};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Build the XOR model and its inputs for one gradient descent step.
    let (model, inputs, targets) = xor_problem()?;
    let learning_rate = Array::scalar(0.1f32)?;

    // Take one step on built-in arrays.
    let (loss, _) = train_step(model, &inputs, &targets, &learning_rate)?;
    println!("loss = {:.4}", loss.elements::<f32>()?[0]);

    Ok(())
}
// ANCHOR_END: main

// ANCHOR: step
fn train_step<A: ArrayOperations>(
    model: Mlp<A>,
    inputs: &A,
    targets: &A,
    learning_rate: &A,
) -> Result<(A, Mlp<A>), DifferentiationError> {
    let (loss, gradients) = differentiate_at(model.clone())
        .with_captures((inputs.clone(), targets.clone()))
        .value_and_gradient(|model, (inputs, targets)| {
            loss(&model, &inputs, &targets)
        })?;
    let model = Parameterwise::from(model)
        - Parameterwise::from(gradients) * learning_rate.clone();
    Ok((loss, model.into_inner()))
}
// ANCHOR_END: step
