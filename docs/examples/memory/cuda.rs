// ANCHOR: imports
use ryft::Array;
use ryft::pjrt::{
    ClientOptions, GpuClientOptions, GpuMemoryAllocator, GpuPlatform,
};
use ryft::xla::{Error, PlacementOptions, Platform, Session};
// ANCHOR_END: imports

// ANCHOR: main
/// Prints the bytes in use, the bytes that the allocator holds and the peak
/// bytes in use on the first GPU of `session`.
fn print_memory(session: &Session, step: &str) -> Result<(), Error> {
    // Compare the bytes in use with the size of the allocator's pool
    // when the plugin reports these statistics.
    if let Some((_, Some(statistics))) =
        session.device_memory_statistics()?.into_iter().next()
    {
        let in_use = statistics.bytes_in_use;
        let held = statistics.pool_bytes;
        let peak = statistics.peak_bytes_in_use;
        println!("{step}: in use = {in_use}, held = {held:?}");
        println!("{step}: peak in use = {peak:?}");
    }

    Ok(())
}

fn main() -> Result<(), Error> {
    // Create a session on CUDA with a best-fit allocator that grows
    // on demand up to half of the memory of each GPU.
    let allocator =
        GpuMemoryAllocator::BFC { memory_fraction: 0.5, preallocate: false };
    let options = GpuClientOptions {
        platform: Some(GpuPlatform::CUDA),
        allocator,
        ..Default::default()
    };
    let session = Session::builder()
        .platform(Platform::Cuda)
        .client_options(ClientOptions::GPU(options))
        .build()?;

    // Reset the peaks, so that they cover only what follows.
    session.clear_device_memory_statistics()?;
    print_memory(&session, "start")?;

    // Place 64 MiB of samples on the first GPU.
    let samples = Array::vector(vec![0.5f32; 1 << 24])?;
    let samples = session.place(samples, PlacementOptions::default())?;
    samples.block_until_ready()?;
    print_memory(&session, "placed")?;

    // Copy the samples to the host. The device buffer stays allocated.
    let host = samples.copy_to_host()?;
    print_memory(&session, "read back")?;

    // Drop the device array, which returns its buffer to the allocator.
    drop(samples);
    print_memory(&session, "dropped")?;
    assert_eq!(host.elements::<f32>()?.len(), 1 << 24);

    Ok(())
}
// ANCHOR_END: main
