// ANCHOR: imports
use ryft::{
    Array, ArrayIrValue, Mul, ProgramError, ReferenceAddUpdate, ReferenceNew,
    ReferenceRead, ScanOptions, differentiate_at, scan,
};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), ProgramError> {
    // Differentiate with respect to the contents of a reference. The
    // function adds the stored value to itself and returns the square of
    // the result.
    let state = ArrayIrValue::Array(Array::scalar(3.0f32)?).reference_new()?;
    let differentiate = || {
        differentiate_at(state.clone()).value_and_gradient(|state| {
            state.add_update(&state.read()?)?;
            let doubled = state.read()?;
            doubled.mul(&doubled)
        })
    };
    let (first, first_gradient) = differentiate()?;
    println!("first: value = {first}, gradient = {first_gradient}");
    println!("state after first call = {}", state.read()?);

    // Repeat the calculation. The first call doubled the contents of
    // the same reference, so this call starts at 6.
    let (second, second_gradient) = differentiate()?;
    println!("second: value = {second}, gradient = {second_gradient}");
    println!("state after second call = {}", state.read()?);
    assert_eq!(first_gradient, ArrayIrValue::Array(Array::scalar(24.0f32)?));
    assert_eq!(second_gradient, ArrayIrValue::Array(Array::scalar(48.0f32)?));

    // Carry a reference through a scan, which runs the body once for each
    // element of `values`. The body adds the element into the reference,
    // returns the reference as the next carry and emits the total so far.
    let total = ArrayIrValue::Array(Array::scalar(0.0f32)?).reference_new()?;
    let values = ArrayIrValue::Array(Array::vector(vec![1.0f32, 2.0, 3.0])?);
    let (_, sums) = scan(
        |_, total, value| {
            total.add_update(&value)?;
            let sum = total.read()?;
            Ok((total, sum))
        },
        total.clone(),
        values,
        ScanOptions::new(),
    )?;
    println!("running sums = {sums}");
    println!("total after scan = {}", total.read()?);

    assert_eq!(total.read()?, ArrayIrValue::Array(Array::scalar(6.0f32)?));

    Ok(())
}
// ANCHOR_END: main
