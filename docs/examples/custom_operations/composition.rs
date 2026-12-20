// ANCHOR: imports
use ryft::{Add, Array, Mul, ProgramError, Sqrt, differentiate_at};
// ANCHOR_END: imports

// ANCHOR: composed
/// Computes `sqrt(a² + b²)` elementwise from built-in operations.
fn composed_hypotenuse<A: Mul + Add + Sqrt>(
    left: &A,
    right: &A,
) -> Result<A, ProgramError> {
    left.mul(left)?.add(&right.mul(right)?)?.sqrt()
}
// ANCHOR_END: composed

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Pair the sides of three triangles. Squaring the last pair of
    // sides overflows `F32` even though their hypotenuse fits.
    let left = Array::vector(vec![3.0f32, 5.0, 1e20])?;
    let right = Array::vector(vec![4.0f32, 12.0, 1e20])?;

    // Compare the composition with the standard library function, which
    // avoids overflowing the intermediate squares.
    let output = composed_hypotenuse(&left, &right)?;
    println!("composed = {:?}", output.elements::<f32>()?);
    println!("f32::hypot = {:?}", 1e20f32.hypot(1e20));

    // Differentiate the composition in forward mode, along the direction
    // that increases both inputs by one.
    let left = Array::vector(vec![3.0f32, 5.0])?;
    let right = Array::vector(vec![4.0f32, 12.0])?;
    let ones = Array::vector(vec![1.0f32, 1.0])?;
    let (_, tangent) = differentiate_at((left, right))
        .jvp((ones.clone(), ones), |(left, right)| {
            composed_hypotenuse(&left, &right)
        })?;
    println!("tangent = {:?}", tangent.elements::<f32>()?);

    Ok(())
}
// ANCHOR_END: main
