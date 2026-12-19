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

    // Pull the point toward (2, 2) and (4, 4) in equal measure. The mean
    // loss differs from the loss for (3, 3) by a constant.
    for (batch, target) in [(1, 2f32), (2, 4.0)] {
        // Compute the mean gradient for this batch of identical examples.
        let target = Array::scalar(target)?;
        let (_, gradients) = differentiate_at(point.clone())
            .with_captures(target)
            .value_and_gradient(|point, target| loss(&point, &target))?;
        let gradient = gradients.coordinates()?;

        // Apply the updates. Only the second batch moves the point.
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
        let first = state.inner_state().adam().first_moments().coordinates()?;
        println!("batch {batch}");
        println!("  gradient = {gradient:.1?}, update = {update:.4?}");
        print!("  accumulated = {accumulated:.1?}, ");
        println!("first moments = {first:.1?}");
    }

    // Check that Adam took one step with the average gradient (-6, -4).
    let adam = state.inner_state().adam();
    let first = adam.first_moments().coordinates()?;
    assert_eq!(adam.count().elements::<i32>()?[0], 1);
    assert!((first[0] + 0.6).abs() < 1e-6 && (first[1] + 0.4).abs() < 1e-6);

    // Restart at (0, 1) with eight examples in the first batch and one
    // in the second. Sum the contributions because each already accounts
    // for its share of the nine examples.
    let point = Point { x: Array::scalar(0f32)?, y: Array::scalar(1f32)? };
    let optimizer =
        MultiSteps::new(Adam::new(0.1), 2)?.with_gradient_mean(false);
    let mut state = optimizer.initialize(&point)?;

    for (count, target) in [(8f32, 2f32), (1.0, 4.0)] {
        // Weight each mean loss before differentiating it.
        let target = Array::scalar(target)?;
        let weight = Array::scalar(count / 9.0)?;
        let (_, gradients) = differentiate_at(point.clone())
            .with_captures((target, weight))
            .value_and_gradient(|point, (target, weight)| {
                Ok(loss(&point, &target)? * weight)
            })?;

        // Keep only the state to see the gradient Adam actually used.
        let (_, next_state) = optimizer.update(
            gradients,
            state,
            &point,
            &UpdateArguments::new(),
        )?;
        state = next_state;
    }

    // Check the first moments against one tenth of the weighted gradient.
    let first = state.inner_state().adam().first_moments().coordinates()?;
    println!("weighted first moments = {first:.4?}");
    assert!((first[0] + 4.0 / 9.0).abs() < 1e-6);
    assert!((first[1] + 2.2 / 9.0).abs() < 1e-6);

    Ok(())
}
// ANCHOR_END: main
