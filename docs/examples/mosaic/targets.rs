// ANCHOR: imports
use ryft::kernels::{KernelCompiler, KernelSchedule};
use ryft::mlir::Context;
use ryft::mosaic::kernels::gpu::{
    Compiler, GpuOperation, Options, Target, tmem_matmul,
};
use ryft::{Array, ArrayType, DataType, Typed, kernel};
// ANCHOR_END: imports

// ANCHOR: product
#[kernel(extension = GpuOperation)]
fn product(
    #[input(data_type = BF16, rank = 2)] left: &Array,
    #[input(data_type = BF16, rank = 2)] right: &Array,
    #[output(data_type = F32, shape = [left.shape()[0], right.shape()[1]])]
    output: &mut Array,
) {
    // Multiply the two matrices with an accumulator in tensor memory.
    output.store(tmem_matmul(left.load(), right.load()));
}
// ANCHOR_END: product

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Build and verify the portable kernel for five `F32` samples.
    let samples = Array::vector(vec![-2.0f32, 1.0, 3.0, -4.0, 5.0])?;
    let definition = square_samples::definition(&samples.r#type())?;
    let kernel = definition.verify()?;

    // Try a target older than Hopper.
    if let Err(error) = Target::new(8, 0) {
        println!("{error}");
    }

    // Lower the kernel for a Hopper GPU and verify the MLIR module.
    let target = Target::new(9, 0)?;
    let options = Options::default();
    let schedule = KernelSchedule::default();
    let mlir_context = Context::new();
    let module = Compiler.module(
        &mlir_context,
        &kernel,
        &target,
        &options,
        &schedule,
    )?;
    println!("module verified: {}", module.verify()?);

    // Compile the kernel, which serializes the module to the bytecode that
    // the CUDA PJRT plugin compiles and launches.
    let compiled = kernel.compile(&Compiler, &target, &options, &schedule)?;
    for (index, buffer) in compiled.buffer_types().iter().enumerate() {
        println!("buffer {index}: {buffer}");
    }
    println!("parameter slots: {:?}", compiled.parameter_slots());

    // Verify the tensor memory product for a `[128, 16]` and a `[16, 32]`
    // matrix. Verification needs no GPU.
    let left = ArrayType::new_static(DataType::BF16, [128, 16]);
    let right = ArrayType::new_static(DataType::BF16, [16, 32]);
    let definition = product::definition(&left, &right)?;
    let kernel = definition.verify()?;

    // Admit it for two Blackwell targets with 128 threads per block.
    for (major, minor) in [(10, 0), (12, 1)] {
        let target = Target::new(major, minor)?.with_threads_per_block(128)?;
        match Compiler.admit(&kernel, &target, &options, &schedule) {
            Ok(()) => println!("{major}.{minor}: admitted"),
            Err(error) => println!("{major}.{minor}: {error}"),
        }
    }

    Ok(())
}
// ANCHOR_END: main
