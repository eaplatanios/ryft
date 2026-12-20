// ANCHOR: imports
use std::num::NonZeroUsize;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use ryft::cuda::kernels::cutile::{Compiler, Options, Target};
use ryft::cuda::xla::{
    CuTileCustomCallAdapter, DeviceExtension, runtime_provider,
};
use ryft::kernels::{
    DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS, KernelCompilerConfiguration,
    KernelSchedule,
};
use ryft::xla::{
    CompilationOptions, CompiledKernel, CompiledKernelError, FromPjrt,
    KernelCompilerBinding, KernelTuner, KernelTuningBudget, PlacementOptions,
    Platform, RuntimeExtensions, Session, SessionKernelTuningRunner,
};
use ryft::{Array, Device, Typed, kernel};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Use the same verification limit for compilation and restoration.
    const LIMIT: usize = DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS;

    // Choose whether to tune and save first or load our own trusted files.
    let load_only = match std::env::args_os().nth(1) {
        None => false,
        Some(flag) if flag == "--load-trusted" => true,
        _ => return Err("expected --load-trusted or no argument".into()),
    };

    // Compute the expected squares with the host interpreter.
    let samples = Array::vector(vec![-2.0f32, 1.0, 3.0, -4.0, 5.0])?;
    let expected = square_samples(&samples)?;

    // Open the CUDA client and build the cuTile target from the compute
    // capability of its first device.
    let client = Platform::Cuda.client(None)?;
    let devices = client.addressable_devices()?;
    let device = devices.into_iter().next().ok_or("no CUDA device")?;
    let capability = device.cuda_compute_capability()?;
    let target = Target::new(capability.major(), capability.minor())?;

    // Skip all toolchain queries when loading an existing bundle.
    if !load_only {
        // Verify the definition once for tuning and create a session whose
        // mesh selects a single device for the candidate programs.
        let definition = square_samples::definition(&samples.r#type())?;
        let kernel = definition.verify()?;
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
        let compiler = Compiler::from_env();
        let options = Options::default();
        let mut runner = SessionKernelTuningRunner::new(
            &session,
            CompilationOptions::new(mesh.clone()),
            &kernel,
            compiler.clone(),
            target,
            options.clone(),
            CuTileCustomCallAdapter,
            b"five-samples-v1",
            candidates,
            budget,
        )?;

        // Ask a tuner tied to this session to measure every candidate. The
        // request gives us the schedule that corresponds to each median.
        let tuner = KernelTuner::for_session(&session);
        let result = runner.tune(&tuner, &AtomicBool::new(false))?;
        let request = runner.request();
        for (index, schedule) in request.candidates().iter().enumerate() {
            let median = result.median_duration(index).ok_or("no samples")?;
            eprintln!("{schedule:?}: median {median:?}");
        }
        let best = *result.best_schedule(request).ok_or("no best schedule")?;
        eprintln!("best: {best:?}");

        // Record the compiler configuration so another process can recreate
        // the winning binding without a CUDA toolkit.
        let key = compiler.configuration_key(&target, &options, &best)?;
        let binding = KernelCompilerBinding::new(
            compiler,
            target,
            options,
            best,
            CuTileCustomCallAdapter,
            LIMIT,
        )?;

        // Compile with that binding and save both files together.
        let options =
            CompilationOptions::new(mesh).with_kernel_compiler_binding(binding);
        let compiled = session.compile_kernel(&definition, options, LIMIT)?;
        std::fs::write("square_samples.kernel", compiled.serialize()?)?;
        std::fs::write("square_samples.config", key)?;
    }

    // Recover the schedule from the bundle and recreate the binding with
    // the saved configuration, live target and original compiler options.
    let bytes = std::fs::read("square_samples.kernel")?;
    let restored = CompiledKernel::deserialize(&bytes, LIMIT)?;
    let best = restored.report().compiler_report().requested_schedule();
    let key = std::fs::read("square_samples.config")?;
    let binding = KernelCompilerBinding::new(
        Compiler::from_configuration(&key)?,
        target,
        Options::default(),
        best,
        CuTileCustomCallAdapter,
        LIMIT,
    )?;

    // Install a launcher for CUDA kernels in restored XLA executables.
    // SAFETY: This session runs only our own trusted bundle. The verified
    // kernel and cuTile adapter agree on the ABI and buffer bounds. Ryft
    // owns the buffers through completion. No other code resets the device
    // or captures CUDA graphs during execution or cleanup.
    let provider = unsafe { runtime_provider() };
    let extensions = RuntimeExtensions::new().with_provider(provider)?;
    let runtime =
        Session::builder().client(client).runtime_extensions(extensions);
    let runtime = runtime.build()?;
    let mesh = runtime.mesh([])?;
    let loaded = runtime.load_kernel(&restored, &binding, &mesh)?;

    // Wait for the input transfer before starting the clock.
    let placement = PlacementOptions::to(Device::from_pjrt(&device)?);
    let input = runtime.place(samples, placement)?;
    input.block_until_ready()?;

    // Compare the time to submit the work with the time until the device
    // finishes it. Both intervals start just before submission.
    let start = Instant::now();
    let execution = loaded.execute_async(vec![input])?;
    let submitted = start.elapsed();
    let outputs = execution.block_until_ready()?;
    let completed = start.elapsed();
    eprintln!("submitted after {submitted:?}, completed after {completed:?}");

    // Check the result against the interpreter outside the timed interval.
    let squares = outputs[0].copy_to_host()?;
    assert_eq!(squares, expected);
    println!("squares = {squares}");

    // Stop here on a machine without the compiler tools.
    if load_only {
        return Ok(());
    }

    // Change the cluster size in a live binding. Loading the same bundle
    // must now fail the compiler configuration check.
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
        Err(CompiledKernelError::Invalid { message }) => {
            assert_eq!(message, "compiler binding configuration mismatch");
            println!("invalid compiled kernel: {message}");
        }
        Err(error) => return Err(error.into()),
    }

    Ok(())
}
// ANCHOR_END: main
