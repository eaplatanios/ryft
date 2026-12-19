// ANCHOR: imports
use ryft::{
    Array, ArrayOperations, Parameter, Parameterized, ProgramError,
    differentiate_at,
};
use ryft_optimizers::{
    Adam, MultiSteps, Optimizable, Optimizer, UpdateArguments,
};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Start at (0, 1).
    let mut point = Point { x: Array::scalar(0f32)?, y: Array::scalar(1f32)? };

    // Average the gradients of two batches before each Adam update.
    let optimizer = MultiSteps::new(Adam::new(0.1), 2)?;
    let mut state = optimizer.initialize(&point)?;

    // The two batches pull the point toward (2, 2) and (4, 4). Their average
    // loss differs from the loss for (3, 3) by a constant, so both losses
    // have the same gradients.
    for (batch, target) in [(1, 2f32), (2, 4.0)] {
        // Compute the gradients for this batch and pass them to the
        // optimizer.
        let target = Array::scalar(target)?;
        let (_, gradients) = differentiate_at(point.clone())
            .with_captures(target)
            .value_and_gradient(|point, target| loss(&point, &target))?;
        let gradient = gradients.coordinates()?;
        let (updates, next_state) = optimizer.update(
            gradients,
            state,
            &point,
            &UpdateArguments::new(),
        )?;
        let update = updates.coordinates()?;
        point = point.apply_updates(updates)?;
        state = next_state;

        // Read the accumulated gradients and the first moments of Adam.
        let accumulated = state.accumulated_gradients().coordinates()?;
        let m = state.inner_state().adam().first_moments().coordinates()?;
        println!("batch {batch}");
        println!("  gradient = {gradient:.1?}, update = {update:.4?}");
        println!("  accumulated = {accumulated:.1?}, first moments = {m:.1?}");
    }

    // Check that Adam took one step with the average gradient (-6, -4).
    let adam = state.inner_state().adam();
    let m = adam.first_moments().coordinates()?;
    assert_eq!(adam.count().elements::<i32>()?[0], 1);
    assert!((m[0] + 0.6).abs() < 1e-6 && (m[1] + 0.4).abs() < 1e-6);

    Ok(())
}
// ANCHOR_END: main
