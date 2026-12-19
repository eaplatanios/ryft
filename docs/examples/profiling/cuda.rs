// ANCHOR: imports
use std::path::Path;

use ryft::xla::{
    CompilationOptions, Error, PlacementOptions, Platform,
    ProfileGuidedOptimizationOptions, Session, jit,
};
use ryft::{Array, ArrayType, DiskCache, Mul, ProgramError, Reduce};
// ANCHOR_END: imports

// ANCHOR: main
/// Creates a session on CUDA whose `jit` functions optimize themselves with
/// profiles of their own executions. The session persists executables and
/// profiles in a disk cache in `directory`.
fn new_session(
    directory: &Path,
    options: ProfileGuidedOptimizationOptions,
) -> Result<Session, Error> {
    Session::builder()
        .platform(Platform::Cuda)
        .profile_guided_optimization(options)
        .disk_cache(DiskCache::open(directory)?)
        .build()
}

/// Calls a new compiled version of `energy` `calls` times and prints the
/// phase of its profile-guided optimization after each call.
fn run(session: &Session, calls: usize) -> Result<(), Error> {
    // Create a dispatcher that inherits the policy of this session.
    let options = CompilationOptions::new(session.mesh([])?);
    let compiled = jit::<_, ArrayType, ArrayType, _>(
        |(), samples| Ok(energy(samples)?),
        session,
        options,
    );

    // Reuse the same specialization on each call. Wait for its result
    // before checking the energy and reading the phase.
    for call in 0..calls {
        let input = Array::vector(vec![-2.0f32, 0.0, 3.0])?;
        let input = session.place(input, PlacementOptions::default())?;
        let output = compiled.execute((), input)?;
        let output = output.copy_to_host()?.elements::<f32>()?;
        assert_eq!(output, [13.0]);
        for (phase, _) in compiled.profile_guided_specializations() {
            println!("call {call}: {phase:?}");
        }
    }

    // Print what the lifecycle of the only specialization did.
    for (_, statistics) in compiled.profile_guided_specializations() {
        println!(
            "baseline = {}, warmup = {}, profiled = {}, optimized = {}",
            statistics.baseline_executions(),
            statistics.warmup_executions(),
            statistics.profile_attempts(),
            statistics.optimized_executions(),
        );
        println!(
            "persisted = {}, restored = {}",
            statistics.persisted_profiles(),
            statistics.profile_restoration_hits(),
        );
    }

    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Collect two profiles in at most four attempts after one warmup call.
    let options = ProfileGuidedOptimizationOptions::new(2, 4)?;
    let directory = tempfile::tempdir()?;

    // Profile, recompile and persist the profile in the first session.
    println!("first session:");
    run(&new_session(directory.path(), options)?, 5)?;

    // Restore the persisted profile in a second session.
    println!("second session:");
    run(&new_session(directory.path(), options)?, 1)?;
    directory.close()?;

    Ok(())
}
// ANCHOR_END: main
