// ANCHOR: imports
use ryft::xla::{Error, PlacementOptions, Session, Value};
use ryft::{
    Array, Indexing, ReferenceAddUpdate, ReferenceFreeze, ReferenceNew,
    ReferenceRead, ReferenceWrite, index,
};
// ANCHOR_END: imports

// ANCHOR: main
/// Copies an array value to the host (i.e., to a Rust data structure).
fn host(value: &Value) -> Result<Array, Error> {
    let array = value.as_array().expect("reads return arrays");
    Ok(array.copy_to_host()?)
}

fn main() -> Result<(), Error> {
    // Create a session, which connects this program to the devices that
    // XLA can run on, and a function that places host values on a device.
    // `Value` is the array IR value of XLA, which can hold an array, a
    // runtime dimension or a reference.
    let session = Session::new()?;
    let device = |values: Vec<f32>| -> Result<Value, Error> {
        let array = Array::vector(values)?;
        Ok(Value::Array(session.place(array, PlacementOptions::default())?))
    };

    // Allocate a reference whose initial contents are four counts.
    let zeros = device(vec![0.0f32; 4])?;
    let counts = zeros.reference_new()?;
    println!("counts: {counts}");
    println!("initial read: {}", host(&counts.read()?)?);

    // Add an update into the stored array and read it again.
    counts.add_update(&device(vec![1.0f32, 0.0, 2.0, 0.0])?)?;
    println!("after add_update: {}", host(&counts.read()?)?);

    // Derive a view of the two middle elements. Writing through the view
    // changes the elements that the original handle sees.
    let middle = counts.at(&index![1..3]).view()?;
    middle.write(&device(vec![5.0f32, 6.0])?)?;
    println!("view read: {}", host(&middle.read()?)?);
    println!("counts read: {}", host(&counts.read()?)?);

    // Try writing three elements through the two-element view. Check
    // that the rejected write leaves the last count unchanged.
    let replacement = device(vec![5.0f32, 6.0, 7.0])?;
    let error = middle.write(&replacement).expect_err("wrong view length");
    println!("write error: {error}");
    let unchanged = counts.read()?;
    println!("after rejected write: {}", host(&unchanged)?);

    // Widen the view to include the last count and retry the same write.
    let tail = counts.at(&index![1..4]).view()?;
    tail.write(&replacement)?;
    println!("wider view: {}", host(&tail.read()?)?);

    // Freeze the reference to take its final contents. A clone of the
    // handle names the same allocation, so it cannot be read afterward.
    let alias = counts.clone();
    let last = host(&counts.freeze()?)?;
    println!("frozen value: {last}");
    let error = alias.read().expect_err("the allocation is frozen");
    println!("read after freeze: {error}");

    // Print the array that the reference started from. Updates replace the
    // stored value and leave this array unchanged.
    println!("zeros: {}", host(&zeros)?);

    // Read the earlier snapshot back from the device after the freeze.
    // Only the successful write changed the last count.
    let unchanged = host(&unchanged)?;
    assert_eq!(unchanged, Array::vector(vec![1.0f32, 5.0, 6.0, 0.0])?);
    assert_eq!(last, Array::vector(vec![1.0f32, 5.0, 6.0, 7.0])?);

    Ok(())
}
// ANCHOR_END: main
