// ANCHOR: imports
use ryft::{Array, Mul, ProgramError, Reduce, differentiate_at, trace};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Choose a direction that changes only the last sample.
    let samples = Array::vector(vec![-2.0f32, 0.0, 3.0])?;
    let tangent = Array::vector(vec![0.0f32, 0.0, 1.0])?;

    // Trace forward mode differentiation of `energy`. The tangent is the
    // direction in which the samples change, and it is a second input.
    let (_, program) = trace(
        |(samples, tangent)| {
            let (value, derivative) =
                differentiate_at(samples).jvp(tangent, energy)?;
            Ok((value, derivative))
        },
        (samples, tangent.clone()),
    )?;
    println!("{program}");

    // Interpret the program on a second signal and compare the result with
    // eager forward mode differentiation.
    let next = Array::vector(vec![1.0f32, 2.0, 2.0])?;
    let (value, derivative) =
        program.interpret((next.clone(), tangent.clone()))?;
    let eager = differentiate_at(next).jvp(tangent, energy)?;
    println!("value = {:?}", value.elements::<f32>()?);
    println!("derivative = {:?}", derivative.elements::<f32>()?);
    assert_eq!((value, derivative), eager);

    Ok(())
}
// ANCHOR_END: main
