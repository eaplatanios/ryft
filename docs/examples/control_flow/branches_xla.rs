// ANCHOR: imports
use ryft::xla::{Error, PlacementOptions, Session};
use ryft::{
    Array, ArrayOperations, BatchAxis, Condition, NestedTracingContext,
    ProgramError, Reduce, Sqrt, Tracer, batch, differentiate_at,
};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Error> {
    // Create a session, which connects this program to the devices that
    // XLA can run on, and a function that copies a host array to a device.
    let session = Session::new()?;
    let place =
        |array: Array| session.place(array, PlacementOptions::default());

    // Call the function with a condition on two scalars, one on each side
    // of 1, and differentiate it at both.
    for x in [-4.0f32, 4.0] {
        let x = place(Array::scalar(x)?)?;
        let value = extended_sqrt(x.clone())?.copy_to_host()?;
        let gradient = differentiate_at(x.clone()).gradient(extended_sqrt)?;
        let gradient = gradient.copy_to_host()?;
        let x = x.copy_to_host()?;
        println!("condition at {x}: value {value}, gradient {gradient}");
    }

    // Compute the same function for both elements of a vector with
    // `select`, and differentiate the sum of its elements.
    let inputs = place(Array::vector(vec![-4.0f32, 4.0])?)?;
    let value = extended_sqrt_select(&inputs)?.copy_to_host()?;
    let gradient = differentiate_at(inputs.clone())
        .gradient(|x| extended_sqrt_select(&x)?.sum(&[0]))?;
    let gradient = gradient.copy_to_host()?;
    println!("select: value {value}, gradient {gradient}");
    assert!(gradient.elements::<f32>()?[0].is_nan());

    // Guard the input of the square root, which removes the NaN.
    let gradient = differentiate_at(inputs.clone())
        .gradient(|x| extended_sqrt_guarded(&x)?.sum(&[0]))?;
    let gradient = gradient.copy_to_host()?;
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
    let value = value.copy_to_host()?;
    let gradient = gradient.copy_to_host()?;
    println!("batched condition: value {value}, gradient {gradient}");
    assert_eq!(gradient.elements::<f32>()?, vec![0.5, 0.25]);

    Ok(())
}
// ANCHOR_END: main
