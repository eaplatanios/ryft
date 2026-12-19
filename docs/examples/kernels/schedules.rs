// ANCHOR: imports
use std::num::NonZeroUsize;

use ryft::cuda::kernels::cutile::{Compiler, Options, Target};
use ryft::kernels::{KernelCompiler, KernelSchedule};
use ryft::xla::{KernelExecutionFacts, KernelTarget, Session};
use ryft::{Array, Typed, kernel};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Build and verify the definition for five `F32` samples.
    let samples = Array::vector(vec![-2.0f32, 1.0, 3.0, -4.0, 5.0])?;
    let definition = square_samples::definition(&samples.r#type())?;
    let kernel = definition.verify()?;

    // Describe four schedules. Each one asks the compiler for different
    // execution hints, and the kernel computes the same squares under all.
    let two = NonZeroUsize::new(2).ok_or("zero is not a count")?;
    let schedules = [
        ("default", KernelSchedule::default()),
        ("stages", KernelSchedule::new().with_pipeline_stages(two)),
        ("workers", KernelSchedule::new().with_persistent_workers(two)),
        ("scratch", KernelSchedule::new().with_maximum_scratch_bytes(4096)),
    ];

    // Ask cuTile how it would treat each schedule for compute capability
    // 12.1. A report starts no tool, so it needs no CUDA toolkit or GPU.
    let compiler = Compiler::from_env();
    let target = Target::new(12, 1)?;
    let options = Options::default();
    let hints =
        ["pipeline_stages", "persistent_workers", "maximum_scratch_bytes"];
    for (name, schedule) in &schedules {
        let report = compiler.report(&kernel, &target, &options, schedule);
        println!("{name}:");
        for (setting, outcome) in report.settings() {
            if hints.contains(&setting.as_str()) {
                println!("  {setting}: {outcome:?}");
            }
        }
    }

    // Check the target against the devices of this session, as tuning,
    // compilation and loading do before they run anything.
    let session = Session::new()?;
    let mesh = session.mesh([])?;
    let facts = KernelExecutionFacts::from_target(session.target()?, &mesh)?;
    println!("platform = {}", facts.platform_name());
    match target.admit_execution(&facts) {
        Ok(()) => return Err("expected an incompatible platform".into()),
        Err(error) => println!("{error}"),
    }

    Ok(())
}
// ANCHOR_END: main
