// ANCHOR: imports
use ryft::xla::{PlacementOptions, Session};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (model, inputs, targets) = xor_problem()?;
    let learning_rate = Array::scalar(0.2f32)?;

    // Create a session, which connects this program to the devices that
    // XLA can run on, and copy the model and the data to a device.
    let session = Session::new()?;
    let (mut model, inputs, targets, learning_rate) = session.place(
        (model, inputs, targets, learning_rate),
        PlacementOptions::default(),
    )?;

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
                loss.copy_to_host()?.elements::<f32>()?[0]
            );
        }
    }

    // Perform a forward pass to get the predictions and copy them
    // to the host (i.e., to a Rust data structure).
    let predictions = model.forward(&inputs)?;
    let predictions = predictions.copy_to_host()?.elements::<f32>()?;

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
