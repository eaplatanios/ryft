// ANCHOR: imports
use ryft::{
    Array, ArrayOperations, BatchAxis, Condition, NestedTracingContext,
    ProgramError, Reduce, Sqrt, Tracer, batch, differentiate_at,
};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), ProgramError> {
    // Call the function with a condition on two scalars, one on each side
    // of 1, and differentiate it at both.
    for x in [-4.0f32, 4.0] {
        let x = Array::scalar(x)?;
        let value = extended_sqrt(x.clone())?;
        let gradient = differentiate_at(x.clone()).gradient(extended_sqrt)?;
        println!("condition at {x}: value {value}, gradient {gradient}");
    }

    // Compute the same function for both elements of a vector with
    // `select`, and differentiate the sum of its elements.
    let inputs = Array::vector(vec![-4.0f32, 4.0])?;
    let value = extended_sqrt_select(&inputs)?;
    let gradient = differentiate_at(inputs.clone())
        .gradient(|x| extended_sqrt_select(&x)?.sum(&[0]))?;
    println!("select: value {value}, gradient {gradient}");
    assert!(gradient.elements::<f32>()?[0].is_nan());

    // Guard the input of the square root, which removes the NaN.
    let gradient = differentiate_at(inputs.clone())
        .gradient(|x| extended_sqrt_guarded(&x)?.sum(&[0]))?;
    println!("guarded select: gradient {gradient}");
    assert_eq!(gradient.elements::<f32>()?, vec![0.5, 0.25]);

    // Batch the scalar function and its gradient together. A mapped
    // predicate selects a value and a derivative for each item.
    let (value, gradient) = batch(
        |x| {
            let value = extended_sqrt(x.clone())?;
            let gradient = differentiate_at(x).gradient(extended_sqrt)?;
            Ok((value, gradient))
        },
        inputs.clone(),
        BatchAxis::new(0),
        (BatchAxis::new(0), BatchAxis::new(0)),
        None,
    )?;
    println!("batched condition: value {value}, gradient {gradient}");
    assert_eq!(gradient.elements::<f32>()?, vec![0.5, 0.25]);

    Ok(())
}
// ANCHOR_END: main
