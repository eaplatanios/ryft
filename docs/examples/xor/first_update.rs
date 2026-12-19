// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (model, inputs, targets) = xor_problem()?;

    // Compute the gradients of the loss and read the one for the first
    // weight of the hidden layer.
    let (_, gradients) = differentiate_at(model.clone())
        .with_captures((inputs, targets))
        .value_and_gradient(|model, (inputs, targets)| {
            loss(&model, &inputs, &targets)
        })?;
    let gradient = gradients.hidden.weights.elements::<f32>()?[0];

    // Scale each gradient by the learning rate. The update subtracts
    // this amount from the corresponding weight.
    let learning_rate = Array::scalar(0.2f32)?;
    let scaled = Parameterwise::from(gradients) * learning_rate;
    let update = -scaled.as_inner().hidden.weights.elements::<f32>()?[0];

    // Apply the update and check the new value of the first weight.
    let model = (Parameterwise::from(model) - scaled).into_inner();
    let next = model.hidden.weights.elements::<f32>()?[0];
    print!("gradient = {gradient:.4}, update = {update:.4}, ");
    println!("weight = 0.5000 -> {next:.4}");
    assert!((next - (0.5 - 0.2 * gradient)).abs() < 1e-6);

    Ok(())
}
// ANCHOR_END: main
