// ANCHOR: imports
use ryft::optimizers::{Adam, Optimizable, Optimizer};
use ryft::xla::{PlacementOptions, Session};
use ryft::{
    Array, ArrayOperations, DotDimensionNumbers, Parameter, Parameterized,
    ProgramError, ReductionKind, differentiate_at,
};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Create the model and the four examples as built-in arrays.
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
        // Differentiate with respect to the model. The captured inputs
        // and targets enter the loss but receive no gradients.
        let (loss, gradients) = differentiate_at(model.clone())
            .with_captures((inputs.clone(), targets.clone()))
            .value_and_gradient(|model, (inputs, targets)| {
                loss(&model, &inputs, &targets)
            })?;

        // Turn the gradients into an update. Adam needs no extra arguments.
        let (update, next_state) =
            optimizer.update(&model, gradients, state)?;

        // Carry the new model and Adam's running averages to the next step.
        model = model.apply_update(update)?;
        state = next_state;

        // Read the loss of the model before this update. Copying to the
        // host waits for the loss, so do this only once every 50 steps.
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
