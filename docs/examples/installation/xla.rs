// ANCHOR: imports
use ryft::xla::{Error, PlacementOptions, Session};
use ryft::{Array, Reduce};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Error> {
    // Create a session, which starts the XLA runtime for one platform and
    // manages its devices. Without an accelerator feature, the platform is
    // the CPU.
    let session = Session::new()?;
    println!("platform = {}", session.target()?.platform_name());

    // Create the same array in host memory and copy it to a device.
    let samples = Array::matrix(2, 3, vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0])?;
    let samples = session.place(samples, PlacementOptions::default())?;

    // Sum each column on the device. Copying the result to the host waits
    // for the device to finish computing it.
    let sums = samples.sum(&[0])?;
    let sums = sums.copy_to_host()?.elements::<f32>()?;
    println!("column sums = {sums:?}");
    assert_eq!(sums, vec![5.0, 7.0, 9.0]);

    Ok(())
}
// ANCHOR_END: main
