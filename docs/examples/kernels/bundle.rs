// ANCHOR: imports
use std::num::NonZeroUsize;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use ryft::cuda::kernels::cutile::{Compiler, Options, Target};
use ryft::cuda::xla::{
    CuTileCustomCallAdapter, DeviceExtension, runtime_provider,
};
use ryft::kernels::{
    DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS, KernelSchedule,
};
use ryft::xla::{
    CompilationOptions, CompiledKernel, FromPjrt, KernelCompilerBinding,
    KernelTuner, KernelTuningBudget, PlacementOptions, Platform,
    RuntimeExtensions, Session, SessionKernelTuningRunner,
};
use ryft::{Array, Device, Typed, kernel};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    const LIMIT: usize = DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS;

    // Compute the expected squares with the host interpreter, then verify the
    // definition that every schedule compiles.
    let samples = Array::vector(vec![-2.0f32, 1.0, 3.0, -4.0, 5.0])?;
    let expected = square_samples(&samples)?;
    let definition = square_samples::definition(&samples.r#type())?;
    let kernel = definition.verify()?;

    // Open the CUDA client and build the cuTile target from the compute
    // capability of its first device.
    let client = Platform::Cuda.client(None)?;
    let devices = client.addressable_devices()?;
    let device = devices.into_iter().next().ok_or("no CUDA device")?;
    let capability = device.cuda_compute_capability()?;
    let target = Target::new(capability.major(), capability.minor())?;
    let session = Session::builder().client(client).build()?;
    let mesh = session.mesh([])?;

    // Measure two legal schedules. The runner compiles each one, runs one
    // warmup and five timed calls, and stops each clock only after the
    // device has finished the call.
    let two = NonZeroUsize::new(2).ok_or("zero is not a count")?;
    let candidates = vec![
        KernelSchedule::default(),
        KernelSchedule::new().with_persistent_workers(two),
    ];
    let budget = KernelTuningBudget::new(2, 1, 5, Duration::from_secs(60))?;
    let mut runner = SessionKernelTuningRunner::new(
        &session,
        CompilationOptions::new(mesh.clone()),
        &kernel,
        Compiler::from_env(),
        target,
        Options::default(),
        CuTileCustomCallAdapter,
        b"five-samples-v1",
        candidates,
        budget,
    )?;
    let tuner = KernelTuner::for_session(&session);
    let result = runner.tune(&tuner, &AtomicBool::new(false))?;
    let request = runner.request();
    for (index, schedule) in request.candidates().iter().enumerate() {
        let median = result.median_duration(index).ok_or("no samples")?;
        eprintln!("{schedule:?}: median {median:?}");
    }
    let best = *result.best_schedule(request).ok_or("no best schedule")?;
    eprintln!("best: {best:?}");

    // Compile the best schedule into a bundle and save it.
    let binding = KernelCompilerBinding::new(
        Compiler::from_env(),
        target,
        Options::default(),
        best,
        CuTileCustomCallAdapter,
        LIMIT,
    )?;
    let options = CompilationOptions::new(mesh.clone())
        .with_kernel_compiler_binding(binding.clone());
    let compiled = session.compile_kernel(&definition, options, LIMIT)?;
    std::fs::write("square_samples.kernel", compiled.serialize()?)?;

    // Load the bundle in a new session on the same device, which stands in
    // for another process. A restored executable has no launcher of its own,
    // so the session installs the CUDA kernel runtime.
    // SAFETY: This program controls every program that the session runs, and
    // the only native code it loads is the bundle it compiled above from a
    // verified kernel that stays in bounds. Nothing captures CUDA graphs.
    let provider = unsafe { runtime_provider() };
    let extensions = RuntimeExtensions::new().with_provider(provider)?;
    let runtime =
        Session::builder().client(client).runtime_extensions(extensions);
    let runtime = runtime.build()?;
    let bytes = std::fs::read("square_samples.kernel")?;
    let restored = CompiledKernel::deserialize(&bytes, LIMIT)?;
    let loaded = runtime.load_kernel(&restored, &binding, &mesh)?;

    // Run the loaded kernel. Reading the clock right after submission would
    // measure only the submission, so wait for completion first.
    let placement = PlacementOptions::to(Device::from_pjrt(&device)?);
    let input = runtime.place(samples, placement)?;
    let start = Instant::now();
    let execution = loaded.execute_async(vec![input])?;
    let submitted = start.elapsed();
    let outputs = execution.block_until_ready()?;
    let completed = start.elapsed();
    eprintln!("submitted after {submitted:?}, completed after {completed:?}");
    let squares = outputs[0].copy_to_host()?;
    assert_eq!(squares, expected);
    println!("squares = {squares}");

    // Try to load the bundle with a binding for other compiler options.
    let other = KernelCompilerBinding::new(
        Compiler::from_env(),
        target,
        Options::default().with_cluster_size(Some(2))?,
        best,
        CuTileCustomCallAdapter,
        LIMIT,
    )?;
    match runtime.load_kernel(&restored, &other, &mesh) {
        Ok(_) => return Err("expected a configuration mismatch".into()),
        Err(error) => println!("{error}"),
    }

    Ok(())
}
// ANCHOR_END: main
