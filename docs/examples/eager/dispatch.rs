// ANCHOR: imports
use std::time::{Duration, Instant};

use ryft::xla::{CompilationOptions, Error, PlacementOptions, Session, jit};
use ryft::{Array, ArrayType, Mul, ProgramError, Reduce};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Error> {
    // Create a session, which connects this program to the devices that XLA
    // can run on, and copy a signal of 1,024 samples to a device.
    let start = Instant::now();
    let session = Session::new()?;
    let samples = Array::vector(vec![0.5f32; 1024])?;
    let samples = session.place(samples, PlacementOptions::default())?;
    session.synchronize()?;
    eprintln!("setup: {:.1?}", start.elapsed());

    // Call the function eagerly. Each operation runs as a program of its
    // own, which the session compiles the first time it sees the operation
    // with these input types and finds in its eager dispatch cache later.
    let mut timings = Vec::new();
    for call in 0..100 {
        timings.push(time(&session, || energy(samples.clone()))?);
        if call == 0 {
            report(&session, "eager, after 1 call");
        }
    }
    report(&session, "eager, after 100 calls");
    report_timings("eager", &timings);

    // Call it on a signal of another length. The input types differ,
    // so every operation misses the cache and compiles again.
    let shorter = Array::vector(vec![0.5f32; 512])?;
    let shorter = session.place(shorter, PlacementOptions::default())?;
    energy(shorter)?;
    session.synchronize()?;
    report(&session, "eager, after 512 samples");

    // Create a dispatcher that compiles the whole function for one device
    // on its first call.
    let options = CompilationOptions::new(session.mesh([])?);
    let compiled = jit::<_, ArrayType, ArrayType, _>(
        |(), samples| Ok(energy(samples)?),
        &session,
        options,
    );
    let mut timings = Vec::new();
    for _ in 0..100 {
        timings.push(time(&session, || compiled.execute((), samples.clone()))?);
    }
    let statistics = compiled.statistics();
    println!(
        "compiled, after 100 calls: {} miss, {} hits",
        statistics.dispatch_misses, statistics.dispatch_hits,
    );
    report(&session, "session, at the end");
    report_timings("compiled", &timings);

    // Check that both modes compute the same energy.
    let eager = energy(samples.clone())?.copy_to_host()?.elements::<f32>()?;
    let compiled = compiled.execute((), samples)?;
    let compiled = compiled.copy_to_host()?.elements::<f32>()?;
    println!("energy: eager = {eager:?}, compiled = {compiled:?}");
    assert_eq!(eager, compiled);

    Ok(())
}

/// Measures the time until `call` returns and the remaining time the host
/// spends waiting for the session.
fn time<T, E: Into<Error>>(
    session: &Session,
    call: impl FnOnce() -> Result<T, E>,
) -> Result<(Duration, Duration), Error> {
    let start = Instant::now();
    let output = call().map_err(Into::into)?;
    let dispatch = start.elapsed();
    session.synchronize()?;
    let wait = start.elapsed() - dispatch;

    // Release the output outside both intervals so cleanup adds no time.
    drop(output);

    Ok((dispatch, wait))
}

/// Prints the activity of the eager dispatch cache of `session` and the
/// number of programs that the session compiled so far.
fn report(session: &Session, label: &str) {
    let eager = session.eager_dispatch_statistics();
    let compilations = session.compilation_cache().statistics().compilations;
    println!(
        "{label}: {} misses, {} hits, {} compilations",
        eager.misses, eager.hits, compilations,
    );
}

/// Prints the dispatch and host wait times of the first call and their
/// means over the later calls to standard error.
fn report_timings(label: &str, timings: &[(Duration, Duration)]) {
    let (first, later) = timings.split_first().unwrap();
    let count = later.len() as u32;
    let dispatch = later.iter().map(|time| time.0).sum::<Duration>() / count;
    let wait = later.iter().map(|time| time.1).sum::<Duration>() / count;
    eprintln!(
        "{label} (dispatch + host wait): first call {:.1?} + {:.1?}, \
         later calls {dispatch:.1?} + {wait:.1?}",
        first.0, first.1,
    );
}
// ANCHOR_END: main
