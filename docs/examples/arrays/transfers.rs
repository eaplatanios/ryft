// ANCHOR: imports
use std::collections::BTreeMap;

use ryft::xla::{
    self, CompilationOptions, Error, PlacementOptions, Session, jit,
};
use ryft::{Array, ArrayType, DataType};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Error> {
    // Create a session, which connects this program to the devices that
    // XLA can run on. Live array tracking lets it report the bytes that
    // the arrays it created hold on each device.
    let session = Session::builder().live_array_tracking(true).build()?;
    println!("platform = {}", session.target()?.platform_name());

    // Inspect placement through the mesh, which lists the devices of
    // each array, and the commitment to those devices.
    let describe = |name: &str, array: &xla::Array| {
        let devices = array.mesh().devices();
        let committed = array.is_committed();
        println!("{name}: devices = {devices:?}, committed = {committed}");
    };

    // Count live arrays and their payload bytes per device.
    let report = |when: &str| -> Result<(), Error> {
        let statistics = session.array_statistics();
        let live = statistics.live_arrays;
        let bytes = session.live_array_bytes_by_device()?.unwrap_or_default();
        let bytes = bytes.into_iter().collect::<BTreeMap<_, _>>();
        println!("{when}: live arrays = {live}, bytes by device = {bytes:?}");

        Ok(())
    };

    // Place a structure of two host arrays with one call. Without
    // a target, both land on the first device and stay uncommitted.
    let weights = Array::vector(vec![0.5f32, -1.0, 2.0])?;
    let scale = Array::scalar(2.0f32)?;
    let (weights, scale) =
        session.place((weights, scale), PlacementOptions::default())?;
    describe("weights", &weights);
    describe("scale", &scale);

    // Upload the same weights from their bytes. `from_host_buffer` takes
    // the type of the array separately.
    let r#type = ArrayType::new_static(DataType::F32, [3]);
    let bytes = [0.5f32, -1.0, 2.0].map(f32::to_ne_bytes).concat();
    let uploaded =
        xla::Array::from_host_buffer(&session, r#type, None, None, bytes)?;
    describe("uploaded", &uploaded);
    assert_eq!(uploaded.copy_to_host()?, weights.copy_to_host()?);

    // Copy the weights to device 1, or to the only device on a machine with
    // one. Naming a device commits the copy to it.
    let devices = session.addressable_devices()?;
    let target = devices.get(1).copied().unwrap_or(devices[0]);
    let moved = session.place(weights.clone(), PlacementOptions::to(target))?;
    describe("moved", &moved);

    // Multiply the copy by the scale. The uncommitted scale follows the
    // committed copy to its device, where the multiplication runs.
    let product = &moved * &scale;
    describe("product", &product);
    report("after placement")?;

    // Release these handles to measure only the arrays needed below.
    drop((uploaded, moved, product));
    report("after drop")?;

    // Create a dispatcher on one device for a step that halves its input.
    // Donation lets the runtime reuse the input buffer for the output.
    let options =
        CompilationOptions::new(session.mesh([])?).with_donation_flags(true);
    let step = jit::<_, ArrayType, ArrayType, _>(
        |(), weights| Ok(weights * 0.5f32),
        &session,
        options,
    );

    // Run the step twice with the same input type. The second call can
    // reuse the specialization that the dispatcher found on the first.
    let mut state = weights;
    for _ in 0..2 {
        state = step.execute((), state)?;
    }
    let statistics = step.statistics();
    let (misses, hits) = (statistics.dispatch_misses, statistics.dispatch_hits);
    println!("step: dispatch misses = {misses}, hits = {hits}");

    // Wait until the device has computed the state, without copying it.
    state.block_until_ready()?;

    // Wait for all work that this session has submitted so far.
    session.synchronize()?;

    // Copy the state to the host (i.e., to a Rust data structure).
    let host = state.copy_to_host()?;
    println!("state = {host}");
    assert_eq!(host.elements::<f32>()?, vec![0.125, -0.25, 0.5]);
    report("after two steps")?;

    Ok(())
}
// ANCHOR_END: main
