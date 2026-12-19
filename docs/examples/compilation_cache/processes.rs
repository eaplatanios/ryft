// ANCHOR: imports
use std::path::Path;
use std::process::Command;
use std::time::Duration;

use ryft::xla::{CompilationOptions, Error, PlacementOptions, Session, jit};
use ryft::{Array, ArrayType, DiskCache, Mul, ProgramError, Reduce};
// ANCHOR_END: imports

// ANCHOR: run
/// Computes the energy of one signal with two dispatchers of the same
/// function, calls each twice and prints what the session's cache did.
fn run(session: &Session) -> Result<(), Error> {
    let options = CompilationOptions::new(session.mesh([])?);
    let samples = Array::vector(vec![-2.0f32, 0.0, 3.0])?;
    let samples = session.place(samples, PlacementOptions::default())?;
    for dispatcher in ["first", "second"] {
        let compiled = jit::<_, ArrayType, ArrayType, _>(
            |(), samples| Ok(energy(samples)?),
            session,
            options.clone(),
        );
        for _ in 0..2 {
            let output = compiled.execute((), samples.clone())?;
            let output = output.copy_to_host()?.elements::<f32>()?;
            assert_eq!(output, vec![13.0]);
        }
        let statistics = compiled.statistics();
        println!(
            "  {} dispatcher: misses = {}, hits = {}",
            dispatcher,
            statistics.dispatch_misses,
            statistics.dispatch_hits,
        );
    }

    let statistics = session.compilation_cache().statistics();
    println!(
        "  session cache: memory hits = {}, persistent hits = {}, \
         compilations = {}",
        statistics.memory_hits,
        statistics.persistent_hits,
        statistics.compilations,
    );

    Ok(())
}

/// Returns the number of executables stored in the cache `directory`.
fn stored_executables(directory: &Path) -> Result<usize, Error> {
    let mut count = 0;
    for entry in std::fs::read_dir(directory)? {
        let path = entry?.path();
        if path.extension().is_some_and(|extension| extension == "executable") {
            count += 1;
        }
    }
    Ok(count)
}
// ANCHOR_END: run

// ANCHOR: main
fn main() -> Result<(), Error> {
    // The second process reads the cache directory from the environment
    // variable `RYFT_COMPILATION_CACHE_DIR`, which the first process sets.
    if std::env::args().nth(1).as_deref() == Some("second") {
        let session = Session::builder().disk_cache_from_env().build()?;
        println!("second process:");
        return run(&session);
    }

    // Open a disk cache in a new directory outside the project. The write
    // thresholds of zero store every executable, including the ones that
    // compile in less than the default of one second.
    let directory = std::env::temp_dir()
        .join(format!("ryft-compilation-cache-{}", std::process::id()));
    let cache = DiskCache::open(directory.clone())?
        .with_write_thresholds(Duration::ZERO, 0);

    // Create a session, which connects this program to the devices that
    // XLA can run on. Its compilation cache keeps executables in memory
    // and writes them through to the disk cache.
    let session = Session::builder().disk_cache(cache).build()?;
    println!("first process:");
    run(&session)?;
    let stored = stored_executables(&directory)?;
    println!("  executables on disk = {stored}");

    // Run this program again as a second process that uses the same cache.
    let status = Command::new(std::env::current_exe()?)
        .arg("second")
        .env(DiskCache::ENV_VAR, &directory)
        .status()?;
    assert!(status.success());

    // Delete the cache directory.
    std::fs::remove_dir_all(&directory)?;

    Ok(())
}
// ANCHOR_END: main
