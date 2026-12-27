// ANCHOR: imports
use ryft::kernels::{KernelCompiler, KernelSchedule};
use ryft::mlir::Context;
use ryft::mosaic::kernels::gpu::{
    Compiler, GpuOperation, Launch, LoopSchedule, Mma, Options,
    ProductSchedule, Target, tmem_matmul,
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

#[kernel]
fn project(
    #[input(data_type = BF16, rank = 2)] left: &Array,
    #[input(data_type = BF16, rank = 2)] right: &Array,
    #[input(data_type = BF16, rank = 2)] weights: &Array,
    #[output(data_type = F32, shape = [128, 64])] output: &mut Array,
) {
    // Reuse the same left matrix for four projections. Round each
    // projection to BF16 before adding its weighted contribution.
    let input = left.load();
    let tiles = right.tiles([32, 64]).pad(0.0);
    let factors = weights.tiles([32, 64]).pad(0.0);
    let mut sum = zeros::<f32>([128, 64]);
    for index in 0..4 {
        let tile = tiles.load([index, 0]);
        let weight = factors.load([index, 0]);
        let values = input.dot::<f32>(tile.transpose([1, 0]));
        sum += (values as bf16).dot::<f32>(weight);
    }
    output.store(sum);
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

    // Let the compiler choose the launch for each target.
    for (major, minor) in [(10, 0), (12, 1)] {
        let target = Target::new(major, minor)?;
        match Compiler.admit(&kernel, &target, &options, &schedule) {
            Ok(()) => println!("{major}.{minor}: admitted"),
            Err(error) => println!("{major}.{minor}: {error}"),
        }
    }

    // Allow tensor memory for portable products. Ask the compiler which
    // schedule it selected before emitting any MLIR.
    let matrix = ArrayType::new_static(DataType::BF16, [128, 64]);
    let definition = project::definition(&matrix, &matrix, &matrix)?;
    let kernel = definition.verify()?;
    let target = Target::new(10, 0)?;
    let options = Options::default().with_mma(Mma::Tmem);
    let report = Compiler.report(&kernel, &target, &options, &schedule);
    report.require_applied("product_pipeline")?;

    // Require the division of work and let the compiler size the block.
    let request = LoopSchedule::Products(ProductSchedule::SingleBlock);
    let required = options.clone().with_loop_schedule(request);
    let compiled = kernel.compile(&Compiler, &target, &required, &schedule)?;
    assert_eq!(compiled.launch(), Launch::new(192)?);

    // Reproduce those dimensions while leaving the schedule automatic.
    let pinned = options.with_launch(compiled.launch());
    Compiler.admit(&kernel, &target, &pinned, &schedule)?;

    Ok(())
}
// ANCHOR_END: main
