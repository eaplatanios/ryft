// ANCHOR: imports
use ryft::cuda::xla::DeviceExtension;
use ryft::kernels::{
    DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS, KernelSchedule,
};
use ryft::mosaic::kernels::gpu::{Compiler, Options, Target};
use ryft::mosaic::xla::MosaicGpuCustomCallAdapter;
use ryft::xla::{
    FromPjrt, KernelCompilerBinding, PlacementOptions, Platform, Session,
};
use ryft::{Array, Device, kernel};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Compute the expected squares with the host interpreter.
    let samples = Array::vector(vec![-2.0f32, 1.0, 3.0, -4.0, 5.0])?;
    let expected = square_samples(&samples)?;

    // Open the CUDA client and build the Mosaic GPU target from the compute
    // capability of its first device.
    let client = Platform::Cuda.client(None)?;
    let devices = client.addressable_devices()?;
    let device = devices.into_iter().next().ok_or("no CUDA device")?;
    let capability = device.cuda_compute_capability()?;
    let target = Target::new(capability.major(), capability.minor())?;

    // Create a session that compiles every kernel call with Mosaic GPU. The
    // adapter embeds the bytecode in a `mosaic_gpu_v2` custom call, which
    // the CUDA PJRT plugin compiles and launches.
    let binding = KernelCompilerBinding::new(
        Compiler,
        target,
        Options::default(),
        KernelSchedule::default(),
        MosaicGpuCustomCallAdapter,
        DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS,
    )?;
    let builder = Session::builder().client(client).kernel_compiler(binding);
    let session = builder.build()?;

    // Copy the samples to the device and call the kernel on them. The
    // result stays on the device until it is copied back, which waits for
    // the kernel to finish.
    let placement = PlacementOptions::to(Device::from_pjrt(&device)?);
    let input = session.place(samples, placement)?;
    let squares = square_samples(&input)?.copy_to_host()?;
    assert_eq!(squares, expected);
    println!("squares: {squares}");

    Ok(())
}
// ANCHOR_END: main
