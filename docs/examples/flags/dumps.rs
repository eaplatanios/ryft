// ANCHOR: imports
use std::path::Path;
use std::process::Command;
use std::{env, fs};

use ryft::pjrt::protos::OptionValue;
use ryft::xla::{
    CompilationOptions, PlacementOptions, Session, SessionCompilationOptions,
    jit,
};
use ryft::{Array, ArrayType, Mul, ProgramError, Reduce};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Run the example in a child process so XLA sees the dump directory
    // when it first reads its flags. Keep the directory until the child exits.
    let Some(root) = env::args_os().nth(1) else {
        let directory = tempfile::tempdir()?;
        let dumps = directory.path().join("process");
        let status = Command::new(env::current_exe()?)
            .arg(directory.path())
            .env("XLA_FLAGS", format!("--xla_dump_to={}", dumps.display()))
            .status()?;
        directory.close()?;
        assert!(status.success());

        return Ok(());
    };
    let root = Path::new(&root);

    // Create a session, which connects this program to the devices that XLA
    // can run on, and compile the function with the defaults of the session.
    let session = Session::new()?;
    let samples = Array::vector(vec![-2.0f32, 0.0, 3.0])?;
    let samples = session.place(samples, PlacementOptions::default())?;
    let options = CompilationOptions::new(session.mesh([])?);
    let plain = jit::<_, ArrayType, ArrayType, _>(
        |(), samples| Ok(energy(samples)?),
        &session,
        options.clone(),
    );
    plain.execute((), samples.clone())?;

    // Override the dump directory for one function, and wrap the function in
    // a new dispatcher twice. The override is part of the compilation key, so
    // the first dispatcher compiles the function again, and the second finds
    // that program in the compilation cache of the session.
    let directory = root.join("function").display().to_string();
    let options = options.with_pjrt_compilation_option_override(
        "xla_dump_to",
        OptionValue::StringField(directory),
    );
    for _ in 0..2 {
        let overridden = jit::<_, ArrayType, ArrayType, _>(
            |(), samples| Ok(energy(samples)?),
            &session,
            options.clone(),
        );
        overridden.execute((), samples.clone())?;
    }
    session.synchronize()?;
    let statistics = session.compilation_cache().statistics();
    println!(
        "compilations = {}, memory hits = {}",
        statistics.compilations, statistics.memory_hits
    );

    // Override it for every compilation of another session, including the
    // eager operations that the session runs.
    let directory = root.join("session").display().to_string();
    let defaults = SessionCompilationOptions::new()
        .with_pjrt_compilation_option_override(
            "xla_dump_to",
            OptionValue::StringField(directory),
        );
    let other = Session::builder().compilation_options(defaults).build()?;
    let samples = Array::vector(vec![-2.0f32, 0.0, 3.0])?;
    energy(other.place(samples, PlacementOptions::default())?)?;
    other.synchronize()?;

    // Count the optimized modules that XLA wrote to each directory.
    for name in ["process", "function", "session"] {
        let count = optimized_modules(&root.join(name))?;
        println!("{name}: optimized modules = {count}");
    }

    Ok(())
}

/// Counts the files of optimized modules in `directory`.
fn optimized_modules(directory: &Path) -> std::io::Result<usize> {
    let mut count = 0;
    for entry in fs::read_dir(directory)? {
        let name = entry?.file_name();
        if name.to_string_lossy().ends_with("_after_optimizations.txt") {
            count += 1;
        }
    }
    Ok(count)
}
// ANCHOR_END: main
