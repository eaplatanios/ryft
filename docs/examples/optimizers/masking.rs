// ANCHOR: imports
use ryft::{
    Array, ArrayOperations, Parameter, ParameterPath, Parameterized,
    ProgramError, differentiate_at,
};
use ryft_optimizers::{Adam, Masked, Optimizer, Partition, UpdateArguments};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Start at (0, 1) and move the point toward (3, 3).
    let point = Point { x: Array::scalar(0f32)?, y: Array::scalar(1f32)? };
    let target = Array::scalar(3f32)?;

    // Compute the gradients at the starting point once and use them for both
    // optimizers.
    let (_, gradients) = differentiate_at(point.clone())
        .with_captures(target)
        .value_and_gradient(|point, target| loss(&point, &target))?;

    // Apply Adam to `x` alone. `Masked` passes the update for `y` through
    // unchanged, so `y` receives its raw gradient.
    let x = ParameterPath::root().field("x");
    let masked = Masked::new(Adam::new(0.1), move |path| *path == x);
    let state = masked.initialize(&point)?;
    let (updates, state) = masked.update(
        gradients.clone(),
        state,
        &point,
        &UpdateArguments::new(),
    )?;
    let update = updates.coordinates()?;
    println!("masked:      update = {update:.4?}");
    assert_eq!(update[1], -4.0);
    for (path, _) in state.named_parameters() {
        println!("  state leaf {path}");
    }

    // Freeze `y` instead. `Partition::selective` sends `y` to a rule that
    // returns zeros and trains every other leaf with Adam.
    let y = ParameterPath::root().field("y");
    let frozen = Partition::selective(Adam::new(0.1), move |path| *path == y);
    let state = frozen.initialize(&point)?;
    let (updates, _) =
        frozen.update(gradients, state, &point, &UpdateArguments::new())?;
    let update = updates.coordinates()?;
    println!("partitioned: update = {update:.4?}");
    assert_eq!(update[1], 0.0);

    Ok(())
}
// ANCHOR_END: main
