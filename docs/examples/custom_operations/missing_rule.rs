// ANCHOR: imports
use ryft::differentiate_at;
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Pair the sides of two triangles and use ones as the direction
    // along which to measure the change in each length.
    let left = Array::vector(vec![3.0f32, 5.0])?;
    let right = Array::vector(vec![4.0f32, 12.0])?;
    let ones = Array::vector(vec![1.0f32, 1.0])?;

    // Differentiate `hypotenuse` in forward mode. The family dispatches to the
    // rules of its members, and `hypotenuse` has none, so this does not
    // compile.
    let context = ExtendedContext::new();
    let (_, tangent) = differentiate_at((left, right))
        .in_context(&context)
        .jvp((ones.clone(), ones), |(left, right)| {
            bind_hypotenuse(&left, &right)
        })?;
    println!("tangent = {:?}", tangent.elements::<f32>()?);

    Ok(())
}
// ANCHOR_END: main
