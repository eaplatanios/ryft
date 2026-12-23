// ANCHOR: imports
use ryft::optimizers::{Adam, Optimizable, Optimizer, PolynomialSchedule};
use ryft::{
    Array, ArrayOperations, Parameter, Parameterized, ProgramError,
    differentiate_at,
};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Start at (0, 1) and move the point toward (3, 3).
    let mut point = Point { x: Array::scalar(0f32)?, y: Array::scalar(1f32)? };
    let target = Array::scalar(3f32)?;

    // Give Adam a schedule that reaches `second_rate` after one update.
    let second_rate = 0.05;
    let schedule = PolynomialSchedule::linear(0.1, second_rate, 1)?;
    let optimizer = Adam::new(schedule);
    let mut state = optimizer.initialize(&point)?;

    for step in 1..=2 {
        // Compute the gradients and apply the resulting update.
        let (_, gradients) = differentiate_at(point.clone())
            .with_captures(target.clone())
            .value_and_gradient(|point, target| loss(&point, &target))?;
        let gradient = gradients.coordinates()?;
        let (update, next_state) =
            optimizer.update(&point, gradients, state)?;
        let changes = update.coordinates()?;
        point = point.apply_update(update)?;
        state = next_state;

        // Read the two averages and the two step counts that the state
        // carries into the next update.
        let adam = state.adam();
        let first = adam.first_moments().coordinates()?;
        let second = adam.second_moments().coordinates()?;
        let count = adam.count().elements::<i32>()?[0];
        let rate_count = state.learning_rate().count().elements::<i32>()?[0];
        println!("step {step}");
        println!("  gradient = {gradient:.1?}, update = {changes:.5?}");
        println!(
            "  first moments = {first:.2?}, second moments = {second:.6?}"
        );
        println!("  step counts = {count} (Adam), {rate_count} (schedule)");
    }

    // Check the point using the two normalized gradients at (0.1, 1.1).
    // Changing the rate scales both coordinates of the second update.
    let coordinates = point.coordinates()?;
    println!("point = {coordinates:.5?}");
    let rate = second_rate as f32;
    assert!((coordinates[0] - (0.1 + rate * 0.99897)).abs() < 1e-5);
    assert!((coordinates[1] - (1.1 + rate * 0.99834)).abs() < 1e-5);
    assert_eq!(state.adam().count().elements::<i32>()?[0], 2);
    assert_eq!(state.learning_rate().count().elements::<i32>()?[0], 2);

    Ok(())
}
// ANCHOR_END: main
