// ANCHOR: imports
use ryft::xla::{PlacementOptions, Session};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (model, inputs, targets) = xor_problem()?;

    // Create a session, which connects this program to the devices that
    // XLA can run on, and copy the model and the data to a device.
    let session = Session::new()?;
    let (mut model, inputs, targets) =
        session.place((model, inputs, targets), PlacementOptions::default())?;

    // Create the optimizer and its initial state for this model.
    let optimizer = Adam::new(0.05);
    let mut state = optimizer.initialize(&model)?;
    for step in 0..200 {
        // Compute the loss function and its gradients.
        let (loss, gradients) = differentiate_at(model.clone())
            .with_captures((inputs.clone(), targets.clone()))
            .value_and_gradient(|model, (inputs, targets)| {
                loss(&model, &inputs, &targets)
            })?;

        // Perform a model update as a single optimization step.
        let (updates, next_state) = optimizer.update(
            gradients,
            state,
            &model,
            &UpdateArguments::new(),
        )?;

        model = apply_updates(model, updates)?;
        state = next_state;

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
