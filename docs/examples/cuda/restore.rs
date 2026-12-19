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

    // Create a session on the first CUDA device, which owns the device
    // buffers, and copy the samples to that device.
    let client = Platform::Cuda.client(None)?;
    let devices = client.addressable_devices()?;
    let device = devices.into_iter().next().ok_or("no CUDA device")?;
    let session = Session::builder().client(client).build()?;
    let placement = PlacementOptions::to(Device::from_pjrt(&device)?);
    let input = session.place(samples, placement)?;

    // Bind the image to the resident input and wait for one launch to finish.
    // SAFETY: The cubin comes from our own compilation of this kernel,
    // and `from_manifest` checked it against the verified definition, which
    // writes every output element and stays in bounds. Nothing else in this
    // process resets the device or captures its streams, and the input is
    // not changed while it is bound.
    let mut binding =
        unsafe { CuTileBinding::new(&kernel, compiled, vec![input])? };
    let outputs = binding.submit()?.r#await()?;

    // Copy the result to the host and release the binding before checking
    // the squares against the interpreter.
    let squares = outputs[0].copy_to_host()?;
    binding.shutdown()?;
    assert_eq!(squares, expected);
    println!("squares: {squares}");

    Ok(())
}
// ANCHOR_END: main
