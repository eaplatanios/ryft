// ANCHOR: imports
use ryft::{Array, ProgramError};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), ProgramError> {
    // Create two vectors whose shapes cannot broadcast together.
    let x = Array::vector(vec![1.0f32, 2.0])?;
    let y = Array::vector(vec![1.0f32, 2.0, 3.0])?;

    // Add the two vectors with the operator form, which takes both by value
    // and panics, because it cannot return the error.
    let sum = x + y;
    println!("{sum}");

    Ok(())
}
// ANCHOR_END: main
