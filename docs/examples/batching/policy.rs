// ANCHOR: imports
use ryft::{
    Array, Axis, BatchAxis, BatchedProgram, Compare, OneLike,
    ProgramBatchingOutputAxesPolicy, ShardingDimension, Typed, WhileOptions,
    ZeroLike, trace, r#while,
};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Trace a loop that doubles a value as many times as a counter says.
    let (_, program) = trace(
        |(count, value)| {
            r#while(
                |(count, _)| count.greater_than(&count.zero_like()?),
                |(count, value)| {
                    let one = count.one_like()?;
                    Ok((count - one, value.clone() + value))
                },
                (count, value),
                WhileOptions::new(),
            )
        },
        (Array::scalar(2.0f32)?, Array::scalar(1.5f32)?),
    )?;
    let program = program.into_flat_program();

    // Batch the program over three values that share one counter,
    // once with each output axes policy, and run the batched program.
    let inputs =
        vec![Array::scalar(2.0f32)?, Array::vector(vec![1.0f32, 2.0, 3.0])?];
    for policy in [
        ProgramBatchingOutputAxesPolicy::Natural,
        ProgramBatchingOutputAxesPolicy::AlignAllTo(Axis::from(0)),
        // Leave both axes as the loop produces them. A replicated entry
        // in this policy lets a mapped output keep its axis.
        ProgramBatchingOutputAxesPolicy::AlignEachTo(vec![
            BatchAxis::replicated(),
            BatchAxis::replicated(),
        ]),
    ] {
        println!("{policy:?}:");
        let batched = program.batched(
            3,
            ShardingDimension::Replicated,
            &[BatchAxis::replicated(), BatchAxis::new(0)],
            policy,
        )?;
        let (batched, axes) = batched.into_parts();
        let outputs = batched.interpret(inputs.clone())?;

        // Read the axis and shape of each output alongside its values.
        for (axis, output) in axes.iter().zip(&outputs) {
            let elements = output.elements::<f32>()?;
            println!("  {axis}, {}, {elements:?}", output.r#type());
        }
    }

    Ok(())
}
// ANCHOR_END: main
