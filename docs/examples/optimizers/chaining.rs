// ANCHOR: imports
use ryft::{
    Array, ArrayOperations, Parameter, Parameterized, ProgramError,
    differentiate_at,
};
use ryft_optimizers::{
    Chain, ClipByGlobalNorm, Optimizer, Sgd, UpdateArguments,
};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Start at (0, 1) and move the point toward (3, 3).
    let point = Point { x: Array::scalar(0f32)?, y: Array::scalar(1f32)? };
    let target = Array::scalar(3f32)?;

    // Limit the length of the gradient to 1, then take a gradient descent
    // step with a learning rate of 0.1.
    let optimizer = Chain::new(ClipByGlobalNorm::new(1.0)?, Sgd::new(0.1));
    let state = optimizer.initialize(&point)?;

    // Compute the gradients at the starting point and the first update.
    let (_, gradients) = differentiate_at(point.clone())
        .with_captures(target)
        .value_and_gradient(|point, target| loss(&point, &target))?;
    let (updates, state) =
        optimizer.update(gradients, state, &point, &UpdateArguments::new())?;
    let update = updates.coordinates()?;
    println!("update = {update:.4?}");

    // List the leaves of the chain's state by path.
    for (path, _) in state.named_parameters() {
        println!("state leaf {path}");
    }

    // The gradient (-6, -4) has length √52, so clipping scales it by 1/√52.
    let scale = 0.1 / 52f32.sqrt();
    assert!((update[0] - 6.0 * scale).abs() < 1e-6);
    assert!((update[1] - 4.0 * scale).abs() < 1e-6);

    Ok(())
}
// ANCHOR_END: main
