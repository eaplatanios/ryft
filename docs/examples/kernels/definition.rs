// ANCHOR: imports
use ryft::{Array, Typed, kernel};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Create a signal with a partial tile at the end.
    let samples = Array::vector(vec![-2.0f32, 1.0, 3.0, -4.0, 5.0])?;

    // Build the definition and print its call operation. This needs only the
    // type of the input. No sample has been read yet.
    let definition = square_samples::definition(&samples.r#type())?;
    println!("{}", definition.operation());

    // Verify the definition. This checks it before any body runs.
    definition.verify()?;

    // Interpret the definition on the host, which runs the body once per
    // grid point. The 3 lets the verifier examine all three grid points.
    let outputs = definition.interpret(vec![samples], 3)?;
    assert_eq!(outputs[0].elements::<f32>()?, vec![4.0, 1.0, 9.0, 16.0, 25.0]);

    Ok(())
}
// ANCHOR_END: main
