// ANCHOR: imports
use ryft::{Array, Mul, ProgramError, Reduce, trace};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Supply a signal whose type fixes the input type of the program.
    let samples = Array::vector(vec![-2.0f32, 0.0, 3.0])?;

    // Trace `energy` into a program. Only the type of `samples` matters,
    // a vector of three `F32` values, and its elements are not recorded.
    let (output_type, program) = trace(energy, samples.clone())?;
    println!("output type: {output_type}");
    println!("{program}");

    // Interpret the program on a second signal and compare the result with
    // an eager call of the same function.
    let next = Array::vector(vec![1.0f32, 2.0, 2.0])?;
    let replayed = program.interpret(next.clone())?;
    let eager = energy(next.clone())?;
    println!("replayed = {:?}", replayed.elements::<f32>()?);
    assert_eq!(replayed, eager);

    // Interpret the program on a signal of four samples, which does not
    // match the type that the program was traced for.
    let longer = Array::vector(vec![1.0f32, 2.0, 2.0, 0.0])?;
    let error = program.interpret(longer).expect_err("the type differs");
    println!("error: {error}");

    Ok(())
}
// ANCHOR_END: main
