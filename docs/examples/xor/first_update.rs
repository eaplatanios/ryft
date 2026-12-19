// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Start from the same four examples and the same weight of 0.5.
    let (model, inputs, targets) = xor_problem()?;

    // Create the optimizer and its initial state for this model.
    let optimizer = Adam::new(0.05);
    let state = optimizer.initialize(&model)?;

    // Compute the gradients of the loss and read the one for the first
    // weight of the hidden layer.
    let (_, gradients) = differentiate_at(model.clone())
        .with_captures((inputs, targets))
        .value_and_gradient(|model, (inputs, targets)| {
            loss(&model, &inputs, &targets)
        })?;
    let gradient = gradients.hidden.weights.elements::<f32>()?[0];

    // Compute the first update and read its entry for the same weight.
    let (updates, _) =
        optimizer.update(gradients, state, &model, &UpdateArguments::new())?;
    let update = updates.hidden.weights.elements::<f32>()?[0];

    // Apply the update to the model and read the new value of that weight.
    let model = model.apply_updates(updates)?;
    let next = model.hidden.weights.elements::<f32>()?[0];

    // Compare the update with the learning rate. This gradient is large
    // enough that the stability term barely affects the update.
    print!("gradient = {gradient:.4}, update = {update:.4}, ");
    println!("weight = 0.5000 -> {next:.4}");
    assert!((gradient - 0.2016).abs() < 1e-4);
    assert!((update + 0.05).abs() < 1e-6);
    assert!((next - 0.45).abs() < 1e-6);

    Ok(())
}
// ANCHOR_END: main
