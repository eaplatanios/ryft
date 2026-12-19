// ANCHOR: imports
use ryft::xla::{CompilationOptions, Error, PlacementOptions, Session, jit};
use ryft::{Array, ArrayType, Mul, ProgramError, Reduce};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Error> {
    // Create a session, which connects this program to the devices that
    // XLA can run on, and compile for one of its devices.
    let session = Session::new()?;
    let options = CompilationOptions::new(session.mesh([])?);
    let signals =
        [vec![-2.0f32, 0.0, 3.0], vec![1.0, 2.0, 2.0], vec![4.0, 5.0, 0.0]];

    // Create a new dispatcher for every signal. Each one starts without
    // compiled versions, so every call traces and lowers `energy` again.
    let mut traces = 0;
    for samples in signals.clone() {
        let compiled = jit::<_, ArrayType, ArrayType, _>(
            |(), samples| Ok(energy(samples)?),
            &session,
            options.clone(),
        );
        let input = Array::vector(samples)?;
        let input = session.place(input, PlacementOptions::default())?;
        compiled.execute((), input)?;
        traces += compiled.statistics().traces;
    }
    println!("dispatcher inside the loop: traces = {traces}");
    assert_eq!(traces, 3);
    let cache = session.compilation_cache().statistics();
    println!(
        "XLA compilations = {}, memory hits = {}",
        cache.compilations, cache.memory_hits
    );

    // Create one dispatcher before the loop. It traces once and reuses its
    // version for the later signals of the same shape.
    let compiled = jit::<_, ArrayType, ArrayType, _>(
        |(), samples| Ok(energy(samples)?),
        &session,
        options,
    );
    for samples in signals {
        let input = Array::vector(samples)?;
        let input = session.place(input, PlacementOptions::default())?;
        compiled.execute((), input)?;
    }
    let traces = compiled.statistics().traces;
    println!("dispatcher before the loop: traces = {traces}");
    assert_eq!(traces, 1);

    Ok(())
}
// ANCHOR_END: main
