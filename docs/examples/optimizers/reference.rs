// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Start at (0, 1) and move the point toward (3, 3).
    let mut point = Point { x: Array::scalar(0f32)?, y: Array::scalar(1f32)? };
    let target = Array::scalar(3f32)?;

    // Create Adam with a constant learning rate of 0.1 and its initial state
    // for this point.
    let optimizer = Adam::new(0.1);
    let mut state = optimizer.initialize(&point)?;

    for step in 1..=200 {
        // Compute the gradients of the loss at the current point.
        let (_, gradients) = differentiate_at(point.clone())
            .with_captures(target.clone())
            .value_and_gradient(|point, target| loss(&point, &target))?;

        // Turn the gradients into updates and the next state, and add the
        // updates to the point.
        let (updates, next_state) = optimizer.update(
            gradients,
            state,
            &point,
            &UpdateArguments::new(),
        )?;
        point = point.apply_updates(updates)?;
        state = next_state;

        // Follow the point as it passes the target and returns to it.
        if [1, 2, 50, 100, 200].contains(&step) {
            let coordinates = point.coordinates()?;
            println!("step {step:>3}: point = {coordinates:.4?}");
        }
    }

    // Check that both coordinates reached the target.
    for coordinate in point.coordinates()? {
        assert!((coordinate - 3.0).abs() < 0.001);
    }

    Ok(())
}
// ANCHOR_END: main
