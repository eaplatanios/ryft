// ANCHOR: imports
use ryft::{Array, Mul, ProgramError, Reduce, differentiate_at};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Create an array that holds the three samples of one signal.
    let samples = Array::vector(vec![-2.0f32, 0.0, 3.0])?;

    // Call the function eagerly. Every operation runs on the host as soon
    // as the function reaches it.
    let value = energy(samples.clone())?;
    println!("energy = {:?}", value.elements::<f32>()?);
    assert_eq!(value.elements::<f32>()?, vec![13.0]);

    // Differentiate the same function with respect to every sample.
    let gradient = differentiate_at(samples).gradient(energy)?;
    println!("gradient = {:?}", gradient.elements::<f32>()?);
    assert_eq!(gradient.elements::<f32>()?, vec![-4.0, 0.0, 6.0]);

    Ok(())
}
// ANCHOR_END: main
