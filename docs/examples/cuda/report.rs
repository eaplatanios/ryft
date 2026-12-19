// ANCHOR: imports
use ryft::cuda::kernels::cutile::{Compiler, Options, Target};
use ryft::kernels::{KernelCompiler, KernelSchedule};
use ryft::{Array, Typed, kernel};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Build and verify the definition for five `F32` samples, exactly
    // as for the host interpreter.
    let samples = Array::vector(vec![-2.0f32, 1.0, 3.0, -4.0, 5.0])?;
    let definition = square_samples::definition(&samples.r#type())?;
    let kernel = definition.verify()?;

    // Choose the exact GPU architecture to compile for.
    let target = Target::new(12, 1)?;
    println!("target: {}", target.architecture());

    // Ask the compiler how it would treat the options. A report
    // starts no tool, so it works without the CUDA toolkit.
    let compiler = Compiler::from_env();
    let options = Options::default().with_cluster_size(Some(2))?;
    let schedule = KernelSchedule::default();
    let report = compiler.report(&kernel, &target, &options, &schedule);
    for (name, setting) in report.settings() {
        println!("{name}: {setting:?}");
    }

    // Try an architecture that the compiler does not admit.
    if let Err(error) = Target::new(7, 5) {
        println!("{error}");
    }

    Ok(())
}
// ANCHOR_END: main
