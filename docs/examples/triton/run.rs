// ANCHOR: imports
use ryft::cuda::xla::DeviceExtension;
use ryft::kernels::{
    DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS, KernelSchedule,
};
use ryft::triton::kernels::{Compiler, Options, Target};
use ryft::triton::xla::TritonCustomCallAdapter;
use ryft::xla::{
    FromPjrt, KernelCompilerBinding, PlacementOptions, Platform, Session,
};
use ryft::{Array, Device, Typed, kernel};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Compute the expected squares with the host interpreter.
    let samples = Array::vector(vec![-2.0f32, 1.0, 3.0, -4.0, 5.0])?;
    let expected = square_samples(&samples)?;

    // Open the CUDA client and build the Triton target from the compute
    // capability of its first device.
    let client = Platform::Cuda.client(None)?;
    let devices = client.addressable_devices()?;
    let device = devices.into_iter().next().ok_or("no CUDA device")?;
    let capability = device.cuda_compute_capability()?;
    let target =
        Target::Cuda { major: capability.major(), minor: capability.minor() };

    // Compile the kernel to PTX. The native Triton compiler in the linked
    // archive runs in this process and opens no GPU context.
    let compiler = Compiler::new();
    let options = Options::default();
    let schedule = KernelSchedule::default();
    let definition = square_samples::definition(&samples.r#type())?;
    let kernel = definition.verify()?;
    let compiled = kernel.compile(&compiler, &target, &options, &schedule)?;
    for parameter in compiled.parameter_types() {
        println!("parameter: {parameter}");
    }

    // Create a session that compiles every kernel call with Triton and
    // launches the PTX with the CUDA launcher.
    let binding = KernelCompilerBinding::new(
        compiler,
        target,
        options,
        schedule,
        TritonCustomCallAdapter,
        DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS,
    )?;
    let builder = Session::builder().client(client).kernel_compiler(binding);
    let session = builder.build()?;

    // Copy the samples to the device and call the kernel on them. Copying
    // the result back waits for the kernel to finish.
    let placement = PlacementOptions::to(Device::from_pjrt(&device)?);
    let input = session.place(samples, placement)?;
    let squares = square_samples(&input)?.copy_to_host()?;
    assert_eq!(squares, expected);
    println!("squares: {squares}");

    Ok(())
}
// ANCHOR_END: main
