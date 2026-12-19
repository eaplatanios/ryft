// ANCHOR: imports
use ryft::cuda::kernels::cutile::{Compiler, Options, Target};
use ryft::kernels::KernelSchedule;
use ryft::{Array, Typed, kernel};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Build and verify the definition for five `F32` samples.
    let samples = Array::vector(vec![-2.0f32, 1.0, 3.0, -4.0, 5.0])?;
    let definition = square_samples::definition(&samples.r#type())?;
    let kernel = definition.verify()?;

    // Find `tileiras`, starting with `RYFT_CUTILE_TILEIRAS`. Discovery only
    // picks a path. The compiler checks the installation when it runs.
    let compiler = Compiler::from_env();
    println!("tileiras: {}", compiler.tileiras().display());

    // Compile for compute capability 12.1. This needs the toolkit but no GPU.
    let target = Target::new(12, 1)?;
    let options = Options::default();
    let schedule = KernelSchedule::default();
    let compiled = kernel.compile(&compiler, &target, &options, &schedule)?;
    let artifact = compiled.artifact();
    println!("architecture: {}", artifact.target_architecture());
    println!("grid: {:?}", artifact.launch_dimensions().grid());
    println!("arguments: {:?}", compiled.arguments());

    // Save the manifest and the cubin for a machine without the toolkit.
    std::fs::write("square_samples.json", compiled.manifest())?;
    std::fs::write("square_samples.cubin", artifact.bytes())?;

    Ok(())
}
// ANCHOR_END: main
