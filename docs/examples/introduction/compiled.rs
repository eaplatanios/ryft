// ANCHOR: imports
use ryft::xla::{CompilationOptions, Error, PlacementOptions, Session, jit};
use ryft::{Array, ArrayType, Mul, ProgramError, Reduce};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Error> {
    // Create a session, which connects this program to the devices that
    // XLA can run on. Each placed array retains its session.
    let session = Session::new()?;

    // Compile for one device. A mesh names the devices a function may use,
    // and a mesh with no axes holds a single device.
    let options = CompilationOptions::new(session.mesh([])?);

    // Wrap the function in a dispatcher. Nothing is compiled until the
    // first call supplies an input shape.
    let compiled = jit::<_, ArrayType, ArrayType, _>(
        |(), samples| Ok(energy(samples)?),
        &session,
        options,
    );

    // Change the samples while keeping the input type fixed.
    let signals = [vec![-2.0f32, 0.0, 3.0], vec![1.0f32, 2.0, 2.0]];
    for (samples, expected) in signals.into_iter().zip([13.0, 9.0]) {
        // Copy the samples to the device and run the compiled function.
        let input = Array::vector(samples)?;
        let input = session.place(input, PlacementOptions::default())?;
        let output = compiled.execute((), input)?;

        // Copy the result to the host (i.e., to a Rust data structure),
        // which waits for the device to finish computing it.
        let output = output.copy_to_host()?.elements::<f32>()?;
        println!("energy = {output:?}");
        assert_eq!(output, vec![expected]);
    }

    // Check that the dispatcher missed once and reused the executable
    // on the second call.
    let statistics = compiled.statistics();
    println!(
        "dispatch misses = {}, hits = {}",
        statistics.dispatch_misses, statistics.dispatch_hits
    );
    assert_eq!((statistics.dispatch_misses, statistics.dispatch_hits), (1, 1));

    Ok(())
}
// ANCHOR_END: main
