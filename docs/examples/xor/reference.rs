// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (mut model, inputs, targets) = xor_problem()?;
    let learning_rate = Array::scalar(0.2f32)?;

    for step in 0..200 {
        // Compute the loss function and its gradients.
        let (loss, gradients) = differentiate_at(model.clone())
            .with_captures((inputs.clone(), targets.clone()))
            .value_and_gradient(|model, (inputs, targets)| {
                loss(&model, &inputs, &targets)
            })?;

        // Move each parameter against its gradient. Parameterwise applies
        // the arithmetic to the matching arrays of the two structures.
        let next = Parameterwise::from(model)
            - Parameterwise::from(gradients) * learning_rate.clone();
        model = next.into_inner();

        // Read the loss only when we want to print it.
        if step % 50 == 0 {
            println!(
                "step {step:>3}: loss = {:.4}",
                loss.elements::<f32>()?[0]
            );
        }
    }

    // Perform a forward pass to get the predictions and read their
    // elements as Rust values.
    let predictions = model.forward(&inputs)?;
    let predictions = predictions.elements::<f32>()?;

    println!("predictions = {predictions:.3?}");
    assert_eq!(predictions.len(), 4);
    for (prediction, target) in
        predictions.iter().zip([-1.0f32, 1.0, 1.0, -1.0])
    {
        assert!((prediction - target).abs() < 0.01);
    }

    Ok(())
}
// ANCHOR_END: main
