// ANCHOR: imports
use ryft::{
    Add, Array, ProgramError, Reduce, ReductionKind, differentiate_at, trace,
};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Create two vectors whose shapes do not broadcast against each other.
    let x = Array::vector(vec![1.0f32, 2.0])?;
    let y = Array::vector(vec![1.0f32, 2.0, 3.0])?;

    // When the shapes agree, the fallible form and the operator form compute
    // the same sum. Both borrow their inputs here.
    assert!(x.add(&x)? == &x + &x);

    // Add the two vectors eagerly with the fallible form, which returns the
    // error to the caller.
    let Err(error) = x.add(&y) else {
        panic!("the shapes should not broadcast");
    };
    println!("eager:    {error}");
    assert!(matches!(error, ProgramError::Type(_)));

    // Trace the operator form. `+` has no way to return an error, so it
    // returns a poisoned tracer, and the closure runs to the end.
    let traced = trace(
        |(x, y)| {
            let sum = x + y;
            println!("closure:  {sum}");
            Ok(sum)
        },
        (x.clone(), y.clone()),
    );
    let Err(error) = traced else {
        panic!("tracing should fail");
    };
    println!("traced:   {error}");

    // Differentiate with the fallible form. `?` returns the error from the
    // closure, and the gradient call returns it to the caller.
    let gradient = differentiate_at(x)
        .with_captures(y)
        .gradient(|x, y| x.add(&y)?.reduce(&[0], ReductionKind::Sum));
    let Err(error) = gradient else {
        panic!("differentiation should fail");
    };
    println!("gradient: {error}");

    Ok(())
}
// ANCHOR_END: main
