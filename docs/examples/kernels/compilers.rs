// ANCHOR: compilers
use ryft::cuda::kernels::cutile;
use ryft::cuda::xla::CuTileCustomCallAdapter;
use ryft::kernels::{
    DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS, KernelDefinition,
    KernelSchedule,
};
use ryft::mosaic::kernels::gpu;
use ryft::mosaic::xla::MosaicGpuCustomCallAdapter;
use ryft::xla::KernelCompilerBinding;

fn compilers(
    target: cutile::Target,
    copy: &KernelDefinition,
    ptx: cutile::PtxKernel,
    square: &KernelDefinition,
) -> Result<KernelCompilerBinding, Box<dyn std::error::Error>> {
    // Share the target, schedule and adapter between both cuTile bindings.
    let bind = |options| {
        KernelCompilerBinding::new(
            cutile::Compiler::from_env(),
            target,
            options,
            KernelSchedule::default(),
            CuTileCustomCallAdapter,
            DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS,
        )
    };
    let default = bind(cutile::Options::default())?;
    let native = bind(cutile::Options::new().with_ptx(ptx))?;

    // Target the same device with Mosaic GPU.
    let (major, minor) = target.compute_capability();
    let mosaic = KernelCompilerBinding::new(
        gpu::Compiler,
        gpu::Target::new(major, minor)?,
        gpu::Options::default(),
        KernelSchedule::default(),
        MosaicGpuCustomCallAdapter,
        DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS,
    )?;

    Ok(default.with_kernel(copy, native)?.with_kernel(square, mosaic)?)
}
// ANCHOR_END: compilers

// ANCHOR: derivative
fn derivative_compilers(
    mut binding: KernelCompilerBinding,
    square: &KernelDefinition,
    compiler: &KernelCompilerBinding,
) -> Result<KernelCompilerBinding, Box<dyn std::error::Error>> {
    // Derive the kernels that the gradient with respect to input 0 calls.
    let pullback = square.verify()?.pullback(&[0], &[0])?;

    // Assign the compiler to each of them.
    for definition in pullback.definitions() {
        binding = binding.with_kernel(definition, compiler.clone())?;
    }

    Ok(binding)
}
// ANCHOR_END: derivative
