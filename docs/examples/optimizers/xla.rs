// ANCHOR: imports
use ryft::optimizers::{Adam, Optimizable, Optimizer};
use ryft::xla::{self, PlacementOptions, Session};
use ryft::{
    Array, ArrayOperations, Parameter, Parameterized, ProgramError,
    differentiate_at,
};
// ANCHOR_END: imports

// ANCHOR: coordinates
impl Point<xla::Array> {
    /// Copies both coordinates to the host and reads them as Rust values.
    fn coordinates(&self) -> Result<[f32; 2], xla::Error> {
        let x = self.x.copy_to_host()?.elements::<f32>()?[0];
        let y = self.y.copy_to_host()?.elements::<f32>()?[0];
        Ok([x, y])
    }
}
// ANCHOR_END: coordinates

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Start at (0, 1) and move the point toward (3, 3).
    let point = Point { x: Array::scalar(0f32)?, y: Array::scalar(1f32)? };
    let target = Array::scalar(3f32)?;

    // Create a session, which connects this program to the devices that
    // XLA can run on, and copy the point and the target to a device.
    let session = Session::new()?;
    let (mut point, target) =
        session.place((point, target), PlacementOptions::default())?;

    // Create Adam with a constant learning rate of 0.1 and its initial state
    // for this point. The state lives on the same device as the point.
    let optimizer = Adam::new(0.1);
    let mut state = optimizer.initialize(&point)?;

    for step in 1..=200 {
        // Compute the gradients of the loss at the current point.
        let (_, gradients) = differentiate_at(point.clone())
            .with_captures(target.clone())
            .value_and_gradient(|point, target| loss(&point, &target))?;

        // Compute the update and the next state, then apply the update.
        let (update, next_state) =
            optimizer.update(&point, gradients, state)?;
        point = point.apply_update(update)?;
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
