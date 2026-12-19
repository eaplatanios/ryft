// ANCHOR: imports
use ryft::Array;
use ryft::xla::{Error, PlacementOptions, Platform, Session, SessionError};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Error> {
    // Create a session, which connects this program to the devices that
    // XLA can run on. `Session::new` tries the accelerators whose features
    // are enabled and falls back to the CPU.
    let session = Session::new()?;

    // Print the platform that the session selected and each of its devices.
    let target = session.target()?;
    println!("platform = {}", target.platform_name());
    for device in target.devices() {
        let (id, kind) = (device.device().id(), device.kind());
        let addressable = device.is_addressable();
        println!("device {id}: kind = {kind}, addressable = {addressable}");
    }

    // Place an array and print where it landed. Without a default mesh,
    // an upload goes to the first device this process can address.
    let samples = Array::vector(vec![-2.0f32, 0.0, 3.0])?;
    let placed = session.place(samples.clone(), PlacementOptions::default())?;
    println!("default placement = {:?}", placed.mesh().devices());

    // Place it again through a handle with a default device. The handle
    // shares the session's resources and places uploads on that device.
    // This takes the second device, or the only one on a machine with one.
    let devices = session.addressable_devices()?;
    let device = devices.get(1).copied().unwrap_or(devices[0]);
    let handle = session.with_default_device(device)?;
    let placed = handle.place(samples, PlacementOptions::default())?;
    println!("with a default device = {:?}", placed.mesh().devices());

    // Ask for a specific platform. Naming one turns a silent fallback into
    // an error you can read.
    match Session::builder().platform(Platform::Cuda).build() {
        Err(Error::Session(
            error @ SessionError::UnavailablePlatform { .. },
        )) => println!("{error}"),
        Err(error) => return Err(error),
        Ok(session) => {
            println!("platform = {}", session.target()?.platform_name())
        }
    }

    Ok(())
}
// ANCHOR_END: main
