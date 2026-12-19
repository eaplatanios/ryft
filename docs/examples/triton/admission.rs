// ANCHOR: imports
use ryft::kernels::{KernelCompiler, KernelSchedule};
use ryft::triton::kernels::{Compiler, Options, Target};
use ryft::{Array, ArrayType, DataType, Typed, kernel};
// ANCHOR_END: imports

// ANCHOR: kernel
#[kernel]
fn square_doubles(
    #[input(data_type = F64, rank = 1)] samples: &Array,
    #[output(data_type = F64, shape = [samples.shape()[0]])]
    squares: &mut Array,
) {
    let values = samples.load();
    squares.store(values * values);
}
// ANCHOR_END: kernel

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Build and verify the definition for five `F32` samples.
    let samples = Array::vector(vec![-2.0f32, 1.0, 3.0, -4.0, 5.0])?;
    let definition = square_samples::definition(&samples.r#type())?;
    let kernel = definition.verify()?;

    // Create the compiler, which reads the Triton versions of the linked
    // native archive, and request eight warps and three pipeline stages.
    let compiler = Compiler::new();
    let target = Target::Cuda { major: 12, minor: 1 };
    let options = Options::default().with_warp_count(8)?;
    let schedule = KernelSchedule::new().with_pipeline_stages(3.try_into()?);
    let report = compiler.report(&kernel, &target, &options, &schedule);
    for (name, setting) in report.settings() {
        println!("{name}: {setting:?}");
    }

    // Admit the kernel for a qualified and an unqualified CUDA target.
    for (major, minor) in [(12, 1), (9, 0)] {
        let target = Target::Cuda { major, minor };
        match compiler.admit(&kernel, &target, &options, &schedule) {
            Ok(()) => println!("{major}.{minor}: admitted"),
            Err(error) => println!("{major}.{minor}: {error}"),
        }
    }

    // Admit a kernel whose `F64` parameters Triton does not support.
    let doubles = ArrayType::new_static(DataType::F64, [5]);
    let definition = square_doubles::definition(&doubles)?;
    let kernel = definition.verify()?;
    if let Err(error) = compiler.admit(&kernel, &target, &options, &schedule) {
        println!("{error}");
    }

    Ok(())
}
// ANCHOR_END: main
