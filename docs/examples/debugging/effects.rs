// ANCHOR: imports
use ryft::xla::{
    CompilationOptions, Error, PlacementOptions, PrintCapture, Session, jit,
};
use ryft::{Array, ArrayOperations, ArrayType, ProgramError};
// ANCHOR_END: imports

// ANCHOR: checked_energy
/// Computes the energy of one signal and checks that it stays below 100,
/// printing the intermediate values on the way.
fn checked_energy<A: ArrayOperations>(samples: A) -> Result<A, ProgramError> {
    let samples = samples.print("samples")?;
    let squares = (samples.clone() * samples).print("squares")?;
    let energy = squares.sum(&[0])?.print("energy")?;
    let limit = energy.fill_like(100.0f32)?;
    energy.less_than(&limit)?.assert(
        "the energy must stay below 100",
        &[("energy", energy.clone())],
    )?;
    Ok(energy)
}
// ANCHOR_END: checked_energy

// ANCHOR: main
fn main() -> Result<(), Error> {
    // Create a session whose prints go to a capture in memory instead of to
    // standard error.
    let prints = PrintCapture::new();
    let session = Session::builder().print_sink(prints.clone()).build()?;

    // Wrap the same function in a dispatcher that compiles it for one device.
    let options = CompilationOptions::new(session.mesh([])?);
    let compiled = jit::<_, ArrayType, ArrayType, _>(
        |(), samples| Ok(checked_energy(samples)?),
        &session,
        options,
    );

    for samples in [vec![-2.0f32, 0.0, 3.0], vec![6.0f32, 8.0, 0.0]] {
        // Call the function eagerly. Each print and the assertion run as
        // soon as the function reaches them.
        println!("eager call with {samples:?}");
        let input = Array::vector(samples.clone())?;
        let input = session.place(input, PlacementOptions::default())?;
        let result = checked_energy(input);
        session.effects_barrier()?;
        for line in prints.take_lines() {
            println!("  {line}");
        }
        if let Err(error) = result {
            println!("  error: {error}");
        }

        // Call the compiled function and wait for its effects to finish.
        // Show the printed lines only if the call succeeded, because the
        // prints that run before a failed assertion are not specified.
        println!("compiled call with {samples:?}");
        let input = Array::vector(samples)?;
        let input = session.place(input, PlacementOptions::default())?;
        let result = compiled.execute((), input);
        let result = result.and_then(|_| session.effects_barrier());
        let lines = prints.take_lines();
        match result {
            Ok(()) => lines.iter().for_each(|line| println!("  {line}")),
            Err(error) => println!("  error: {error}"),
        }
    }

    Ok(())
}
// ANCHOR_END: main
