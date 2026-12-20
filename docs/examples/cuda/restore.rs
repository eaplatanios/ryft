// ANCHOR: imports
use ryft::cuda::kernels::cutile::{CompiledKernel, CuTileBinding};
use ryft::kernels::KernelPending;
use ryft::xla::{FromPjrt, PlacementOptions, Platform, Session};
use ryft::{Array, Device, Typed, kernel};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Compute the expected squares with the host interpreter.
    let samples = Array::vector(vec![-2.0f32, 1.0, 3.0, -4.0, 5.0])?;
    let expected = square_samples(&samples)?;

    // Restore the compiled kernel from the saved manifest and cubin. No
    // compiler runs. Ryft lowers the verified kernel again and checks that
    // the manifest and the cubin bytes match it.
    let definition = square_samples::definition(&samples.r#type())?;
    let kernel = definition.verify()?;
    let manifest = std::fs::read("square_samples.json")?;
    let cubin = std::fs::read("square_samples.cubin")?;
    let compiled = CompiledKernel::from_manifest(&kernel, &manifest, cubin)?;

    // Create a CUDA session and copy the samples to its first device.
    let client = Platform::Cuda.client(None)?;
    let devices = client.addressable_devices()?;
    let device = devices.into_iter().next().ok_or("no CUDA device")?;
    let session = Session::builder().client(client).build()?;
    let placement = PlacementOptions::to(Device::from_pjrt(&device)?);
    let input = session.place(samples, placement)?;

    // Bind the image to the resident input and wait for one launch to finish.
    // SAFETY: We compiled this cubin from the verified kernel with the
    // expected ABI and alignment. It stays in bounds and writes every
    // output element. The CUDA PJRT client uses the primary context.
    // Nothing resets it or captures its streams. We move the sole input
    // into the binding. No other code deletes, donates or mutates its
    // buffer or changes its external reference count while bound.
    let mut binding =
        unsafe { CuTileBinding::new(&kernel, compiled, vec![input])? };
    let outputs = binding.submit()?.r#await()?;

    // Release the binding as soon as the launch finishes. The output keeps
    // its storage alive for the comparison with the interpreter.
    binding.shutdown()?;
    let squares = outputs[0].copy_to_host()?;
    assert_eq!(squares, expected);
    println!("squares: {squares}");

    Ok(())
}
// ANCHOR_END: main
