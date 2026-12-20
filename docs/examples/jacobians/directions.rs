// ANCHOR: imports
use ryft::{Array, Mul, ProgramError, Reduce, differentiate_at, trace};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Put the two signals in the rows of a matrix.
    let signals = Array::matrix(2, 3, vec![-2.0f32, 0.0, 3.0, 1.0, 2.0, 2.0])?;

    // Record the operations that each Jacobian runs and print them.
    let (_, forward) = trace(
        |signals| {
            let jacobian =
                differentiate_at(signals).jacobian_forward(energies)?;
            Ok(jacobian.into_values().remove(0))
        },
        signals.clone(),
    )?;
    let (_, reverse) = trace(
        |signals| {
            let jacobian =
                differentiate_at(signals).jacobian_reverse(energies)?;
            Ok(jacobian.into_values().remove(0))
        },
        signals,
    )?;
    println!("{forward}");
    println!();
    println!("{reverse}");

    Ok(())
}
// ANCHOR_END: main
