// ANCHOR: imports
use ryft::cuda::kernels::cutile::{Compiler, Options, Target};
use ryft::cuda::xla::{CuTileCustomCallAdapter, DeviceExtension};
use ryft::kernels::{
    DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS, KernelCall, KernelSchedule,
};
use ryft::xla::{
    CompilationOptions, FromPjrt, KernelCompilerBinding, PlacementOptions,
    Platform, Session, jit,
};
use ryft::{Array, ArrayType, Device, ProgramError, Reduce, kernel};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Compute the expected result with the host interpreter.
    let samples = Array::vector(vec![-2.0f32, 1.0, 3.0, -4.0, 5.0])?;
    let expected = average_power(&samples)?;

    // Open the CUDA client and build the cuTile target from the compute
    // capability of its first device.
    let client = Platform::Cuda.client(None)?;
    let devices = client.addressable_devices()?;
    let device = devices.into_iter().next().ok_or("no CUDA device")?;
    let capability = device.cuda_compute_capability()?;
    let target = Target::new(capability.major(), capability.minor())?;

    // Bind the kernel compiler. `Compiler::from_env` finds `tileiras`
    // through `RYFT_CUTILE_TILEIRAS`, and the adapter turns the compiled
    // kernel into an XLA custom call that the CUDA runtime launches.
    let binding = KernelCompilerBinding::new(
        Compiler::from_env(),
        target,
        Options::default(),
        KernelSchedule::default(),
        CuTileCustomCallAdapter,
        DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS,
    )?;
    let session = Session::builder().client(client).build()?;
    let mesh = session.mesh([])?;
    let options =
        CompilationOptions::new(mesh).with_kernel_compiler_binding(binding);

    // Compile the same function as on the CPU, now with the binding, and
    // run it on the samples. Copying the result to the host waits for the
    // device to finish.
    let compiled = jit::<_, ArrayType, ArrayType, _>(
        |(), samples| Ok(average_power(&samples)?),
        &session,
        options,
    );
    let placement = PlacementOptions::to(Device::from_pjrt(&device)?);
    let input = session.place(samples, placement)?;
    let output = compiled.execute((), input)?.copy_to_host()?;
    assert_eq!(output, expected);
    println!("cuTile = {:?}", output.elements::<f32>()?);

    Ok(())
}
// ANCHOR_END: main
