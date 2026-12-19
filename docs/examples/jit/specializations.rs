// ANCHOR: imports
use std::sync::Arc;

use ryft::xla::{CompilationOptions, Error, PlacementOptions, Session, jit};
use ryft::{Array, ArrayType, Mul, Reduce, ReductionKind};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Error> {
    // Create a session, which connects this program to the devices that
    // XLA can run on, and compile for one of its devices.
    let session = Session::new()?;
    let options = CompilationOptions::new(session.mesh([])?);

    // Wrap the function in a dispatcher. The reduction kind is a static
    // input, so it is fixed while the dispatcher traces the function. The
    // miss reporter prints why the dispatcher could not reuse a version.
    let compiled = jit::<_, ArrayType, ArrayType, _>(
        |kind: ReductionKind, samples| {
            Ok(samples.mul(&samples)?.reduce(&[0], kind)?)
        },
        &session,
        options,
    )
    .with_miss_reporter(Arc::new(|explanation| {
        println!("  miss: {explanation}");
    }));

    // Call the compiled function with different static inputs and shapes.
    let calls = [
        (ReductionKind::Sum, vec![-2.0f32, 0.0, 3.0]),
        (ReductionKind::Sum, vec![1.0f32, 2.0, 2.0]),
        (ReductionKind::Sum, vec![1.0f32, 2.0, 2.0, 0.0]),
        (ReductionKind::Mean, vec![1.0f32, 2.0, 2.0]),
        (ReductionKind::Sum, vec![4.0f32, 5.0, 0.0]),
    ];
    for (kind, samples) in calls {
        println!("{kind:?} of the squares of {samples:?}");
        let input = Array::vector(samples)?;
        let input = session.place(input, PlacementOptions::default())?;
        let output = compiled.execute(kind, input)?;
        let output = output.copy_to_host()?.elements::<f32>()?;
        println!("  = {output:?}");
    }

    // Check what the dispatcher did. Every call was either a hit or a miss,
    // and every miss traced, lowered and requested a compilation.
    let statistics = compiled.statistics();
    println!(
        "hits = {}, misses = {}",
        statistics.dispatch_hits, statistics.dispatch_misses
    );
    println!(
        "traces = {}, lowerings = {}, compilation requests = {}",
        statistics.traces,
        statistics.lowerings,
        statistics.compilation_requests
    );
    assert_eq!((statistics.dispatch_hits, statistics.dispatch_misses), (2, 3));

    // Check how often XLA itself compiled. The session keeps a compilation
    // cache that every function compiled through it shares.
    let cache = session.compilation_cache().statistics();
    println!("XLA compilations = {}", cache.compilations);

    Ok(())
}
// ANCHOR_END: main
