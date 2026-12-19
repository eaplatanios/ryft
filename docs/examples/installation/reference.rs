// ANCHOR: imports
use ryft::{Array, ProgramError, Reduce};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), ProgramError> {
    // Create a rank-2 array with two rows of three samples in host memory.
    let samples = Array::matrix(2, 3, vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0])?;

    // Sum each column. The built-in array computes the result as soon as
    // the call is made.
    let sums = samples.sum(&[0])?;
    let sums = sums.elements::<f32>()?;
    println!("column sums = {sums:?}");
    assert_eq!(sums, vec![5.0, 7.0, 9.0]);

    Ok(())
}
// ANCHOR_END: main
