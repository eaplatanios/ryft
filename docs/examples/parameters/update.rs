// ANCHOR: imports
use ryft::{
    Array, ArrayOperations, DotDimensionNumbers, Parameter, Parameterized,
    Parameterwise, ProgramError, ReductionKind, differentiate_at,
};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Compute the starting loss and a gradient for each model parameter.
    let (model, inputs, targets) = xor_problem()?;
    let (before, gradients) = differentiate_at(model.clone())
        .with_captures((inputs.clone(), targets.clone()))
        .value_and_gradient(|model, (inputs, targets)| {
            loss(&model, &inputs, &targets)
        })?;

    // Take one gradient descent step on every leaf. `Parameterwise` applies
    // `-` and `*` leaf by leaf and gives the learning rate to every leaf.
    let learning_rate = Array::scalar(0.5f32)?;
    let stepped = Parameterwise::from(model.clone())
        - Parameterwise::from(gradients) * learning_rate;
    let stepped = stepped.into_inner();

    // Keep the stepped leaves of the output layer and the original leaves
    // of the hidden layer.
    let output = stepped.clone().filter_parameters(|path, _| {
        path.to_string().starts_with("$.output")
    })?;
    let partial = model.clone().replace_parameters(output)?;
    assert!(partial.hidden.weights == model.hidden.weights);

    // Compare the loss of the three models.
    let loss_of = |model: &Mlp<Array>| -> Result<f32, ProgramError> {
        Ok(loss(model, &inputs, &targets)?.elements::<f32>()?[0])
    };
    println!("before:       {:.4}", before.elements::<f32>()?[0]);
    println!("every leaf:   {:.4}", loss_of(&stepped)?);
    println!("output layer: {:.4}", loss_of(&partial)?);

    Ok(())
}
// ANCHOR_END: main
