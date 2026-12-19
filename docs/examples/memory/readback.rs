// ANCHOR: imports
use ryft::Array;
use ryft::xla::{Error, PlacementOptions, Session};
// ANCHOR_END: imports

// ANCHOR: print_live_arrays
/// Prints how many arrays of `session` are alive and how many bytes they
/// hold on each device.
fn print_live_arrays(session: &Session, step: &str) -> Result<(), Error> {
    // Pair the count, available in every session, with the payload sizes
    // that require live array tracking.
    let live = session.array_statistics().live_arrays;
    let bytes = session.live_array_bytes_by_device()?;
    println!("{step}: live arrays = {live}, bytes by device = {bytes:?}");

    Ok(())
}
// ANCHOR_END: print_live_arrays

// ANCHOR: main
fn main() -> Result<(), Error> {
    // Create a session that also describes each of its live arrays, which
    // lets it total their bytes per device.
    let session = Session::builder().live_array_tracking(true).build()?;

    // Ask the allocator of each device for its statistics.
    for (device, statistics) in session.device_memory_statistics()? {
        println!("device {device}: allocator statistics = {statistics:?}");
    }

    // Place 256 samples on the first device.
    let samples = Array::vector(vec![0.5f32; 256])?;
    let samples = session.place(samples, PlacementOptions::default())?;
    print_live_arrays(&session, "placed")?;

    // Copy the samples to the host. The device array is left as it was.
    let host = samples.copy_to_host()?;
    print_live_arrays(&session, "read back")?;

    // Drop the only handle to the device array so it leaves the live
    // count. The host copy stays usable.
    drop(samples);
    print_live_arrays(&session, "dropped")?;
    assert_eq!(host.elements::<f32>()?.len(), 256);

    Ok(())
}
// ANCHOR_END: main
