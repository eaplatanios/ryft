// ANCHOR: imports
use ryft::{
    Array, ArrayOperations, Parameter, Parameterized, ProgramError,
    differentiate_at,
};
use ryft_optimizers::{
    Adam, LinearSchedule, Optimizable, Optimizer, UpdateArguments,
};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Start at (0, 1) and move the point toward (3, 3).
    let mut point = Point { x: Array::scalar(0f32)?, y: Array::scalar(1f32)? };
    let target = Array::scalar(3f32)?;

    // Create Adam with a learning rate that falls from 0.1 to 0.05 over one
    // update.
    let schedule = LinearSchedule::new(0.1, 0.05, 1)?;
    let optimizer = Adam::new(schedule);
    let mut state = optimizer.initialize(&point)?;
    for step in 1..=2 {
        // Compute the gradients and the updates, and apply the updates.
        let (_, gradients) = differentiate_at(point.clone())
            .with_captures(target.clone())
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

        // Read the two averages and the two step counts that the state
        // carries into the next update.
        let adam = state.adam();
        let m = adam.first_moments().coordinates()?;
        let v = adam.second_moments().coordinates()?;
        let count = adam.count().elements::<i32>()?[0];
        let rate_count = state.learning_rate().count().elements::<i32>()?[0];
        println!("step {step}");
        println!("  gradient = {gradient:.1?}, update = {update:.5?}");
        println!("  first moments = {m:.2?}, second moments = {v:.6?}");
        println!("  step counts = {count} (Adam), {rate_count} (schedule)");
    }

    // Check the point and the step counts after both updates.
    let coordinates = point.coordinates()?;
    println!("point = {coordinates:.5?}");
    assert!((coordinates[0] - 0.14995).abs() < 1e-5);
    assert_eq!(state.adam().count().elements::<i32>()?[0], 2);
    assert_eq!(state.learning_rate().count().elements::<i32>()?[0], 2);

    Ok(())
}
// ANCHOR_END: main
