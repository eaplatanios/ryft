// ANCHOR: imports
use ryft::{
    Array, BatchAxis, BatchingError, Compare, Condition, FillLike, OneLike,
    Print, WhileOptions, ZeroLike, batch, r#while,
};
// ANCHOR_END: imports

// ANCHOR: expected
/// Computes what the batched function should return for one value,
/// with ordinary Rust arithmetic.
fn expected(value: f32) -> (f32, f32) {
    let (mut value, mut steps) = (value.abs(), 0.0);
    while value > 1.0 {
        value *= 0.5;
        steps += 1.0;
    }
    (value, steps)
}
// ANCHOR_END: expected

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Create four inputs that need different numbers of halvings.
    let values = Array::vector(vec![-6.0f32, 0.5, 3.0, 20.0])?;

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

    let halved = halved.elements::<f32>()?;
    let steps = steps.elements::<f32>()?;
    println!("halved = {halved:?}");
    println!("steps = {steps:?}");

    // Compare every batch item with the result of ordinary Rust code.
    for (index, value) in values.elements::<f32>()?.into_iter().enumerate() {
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
    let absolute = absolute.elements::<f32>()?;
    assert_eq!(absolute, vec![6.0, 0.5, 3.0, 20.0]);

    Ok(())
}
// ANCHOR_END: main
