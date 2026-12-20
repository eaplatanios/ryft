// ANCHOR: imports
use ryft::xla::{PlacementOptions, Session};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Create a session, which connects this program to the devices that
    // XLA can run on, and copy the values to a device.
    let session = Session::new()?;
    let values = Array::vector(vec![-6.0f32, 0.5, 3.0, 20.0])?;
    let values = session.place(values, PlacementOptions::default())?;

    // Batch a function with a condition and a loop over the four values.
    // The predicate of each depends on the batch item.
    let (halved, steps) = batch(
        |value| {
            // Negate the value if it is negative.
            let negative = value.less_than(&value.zero_like()?)?;
            let value = negative.condition(
                |value| Ok(-value),
                |value| Ok(value),
                value,
            )?;

            // Halve the value until it is at most 1, and count the halvings.
            let steps = value.zero_like()?;
            let (value, steps) = r#while(
                |(value, _)| value.greater_than(&value.one_like()?),
                |(value, steps)| {
                    let half = value.fill_like(0.5)?;
                    let one = steps.one_like()?;
                    Ok((value * half, steps + one))
                },
                (value, steps),
                WhileOptions::new(),
            )?;

            Ok((value, steps))
        },
        values.clone(),
        BatchAxis::new(0),
        BatchAxis::new(0),
        None,
    )?;

    let halved = halved.copy_to_host()?.elements::<f32>()?;
    let steps = steps.copy_to_host()?.elements::<f32>()?;
    println!("halved = {halved:?}");
    println!("steps = {steps:?}");

    // Compare every batch item with the result of ordinary Rust code.
    let host = values.copy_to_host()?;
    for (index, value) in host.elements::<f32>()?.into_iter().enumerate() {
        assert_eq!((halved[index], steps[index]), expected(value));
    }

    // Try printing only in the branch that negates a negative input.
    // A mapped condition cannot select an effect for individual items.
    let error = batch(
        |value| {
            let negative = value.less_than(&value.zero_like()?)?;
            negative.condition(
                |value| (-value).print("negated"),
                |value| Ok(value),
                value,
            )
        },
        values.clone(),
        BatchAxis::new(0),
        BatchAxis::new(0),
        None,
    );

    let error: BatchingError = error.expect_err("the branch has an effect");
    println!("error: {error}");

    // Print after the condition instead. The print sees the whole batch
    // of absolute values and returns it unchanged.
    let absolute = batch(
        |value| {
            let negative = value.less_than(&value.zero_like()?)?;
            let absolute = negative.condition(
                |value| Ok(-value),
                |value| Ok(value),
                value,
            )?;
            absolute.print("absolute")
        },
        values,
        BatchAxis::new(0),
        BatchAxis::new(0),
        None,
    )?;
    let absolute = absolute.copy_to_host()?.elements::<f32>()?;
    assert_eq!(absolute, vec![6.0, 0.5, 3.0, 20.0]);

    Ok(())
}
// ANCHOR_END: main
