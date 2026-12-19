// ANCHOR: imports
use ryft::{
    Array, ArrayIrValue, Indexing, ProgramError, ReferenceAddUpdate,
    ReferenceFreeze, ReferenceNew, ReferenceRead, ReferenceWrite, index,
};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), ProgramError> {
    // Wrap four counts in an array IR value, which can hold an array, a
    // runtime dimension or a reference. Then allocate a reference whose
    // initial contents are that array.
    let zeros = ArrayIrValue::Array(Array::vector(vec![0.0f32; 4])?);
    let counts = zeros.reference_new()?;
    println!("counts: {counts}");
    println!("initial read: {}", counts.read()?);

    // Add an update into the stored array and read it again.
    let update =
        ArrayIrValue::Array(Array::vector(vec![1.0f32, 0.0, 2.0, 0.0])?);
    counts.add_update(&update)?;
    println!("after add_update: {}", counts.read()?);

    // Derive a view of the two middle elements. Writing through the view
    // changes the elements that the original handle sees.
    let middle = counts.at(&index![1..3]).view()?;
    middle.write(&ArrayIrValue::Array(Array::vector(vec![5.0f32, 6.0])?))?;
    println!("view read: {}", middle.read()?);
    println!("counts read: {}", counts.read()?);

    // Try writing three elements through the two-element view. Check
    // that the rejected write leaves the last count unchanged.
    let replacement =
        ArrayIrValue::Array(Array::vector(vec![5.0f32, 6.0, 7.0])?);
    let error = middle.write(&replacement).expect_err("wrong view length");
    println!("write error: {error}");
    let unchanged = counts.read()?;
    println!("after rejected write: {unchanged}");

    // Widen the view to include the last count and retry the same write.
    let tail = counts.at(&index![1..4]).view()?;
    tail.write(&replacement)?;
    println!("wider view: {}", tail.read()?);

    // Freeze the reference to take its final contents. A clone of the
    // handle names the same allocation, so it cannot be read afterward.
    let alias = counts.clone();
    let last = counts.freeze()?;
    println!("frozen value: {last}");
    let error = alias.read().expect_err("the allocation is frozen");
    println!("read after freeze: {error}");

    // Print the array that the reference started from. Updates replace the
    // stored value and leave this array unchanged.
    println!("zeros: {zeros}");

    // Check that only the successful write changed the last count.
    let before = Array::vector(vec![1.0f32, 5.0, 6.0, 0.0])?;
    assert_eq!(unchanged, ArrayIrValue::Array(before));
    let expected = Array::vector(vec![1.0f32, 5.0, 6.0, 7.0])?;
    assert_eq!(last, ArrayIrValue::Array(expected));

    Ok(())
}
// ANCHOR_END: main
