// ANCHOR: imports
use ryft::{Add, Array, ProgramError, Typed};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), ProgramError> {
    // Create arrays from Rust numbers. Each array takes its data type from
    // the Rust type of its elements, including the 64-bit `f64`.
    let counts = Array::matrix(2, 3, vec![1i32, 2, 3, 4, 5, 6])?;
    let precise = Array::scalar(0.1f64)?;
    println!("counts: {}, precise: {}", counts.r#type(), precise.r#type());

    // Add a Rust number. It is converted to the data type of the array,
    // so 0.7 becomes the integer 0 and the counts do not change.
    let shifted = &counts + 0.7;
    println!("counts + 0.7 = {}: {shifted}", shifted.r#type());
    assert_eq!(shifted, counts);

    // Add a rank-0 `F32` array instead. Promotion gives `F32`,
    // and broadcasting repeats the scalar across the matrix.
    let shifted = counts.add(&Array::scalar(0.7f32)?)?;
    println!("counts + f32 0.7 = {}: {shifted}", shifted.r#type());

    Ok(())
}
// ANCHOR_END: main
