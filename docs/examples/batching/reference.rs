// ANCHOR: imports
use ryft::{
    Array, ArrayOperations, BatchAxis, BatchAxisSpecification,
    DotDimensionNumbers, ParallelReduce, Parameter, Parameterized,
    ProgramError, ReductionKind, Reshape, Slice, Typed, batch,
    differentiate_at,
};
// ANCHOR_END: imports

// ANCHOR: assert_close
/// Checks that two gradients agree leaf by leaf, within `1e-6`.
fn assert_close(
    actual: Mlp<Array>,
    expected: Mlp<Array>,
) -> Result<(), ProgramError> {
    for (actual, expected) in
        actual.into_parameters().zip(expected.into_parameters())
    {
        assert_eq!(actual.r#type(), expected.r#type());
        let actual = actual.elements::<f32>()?;
        let expected = expected.elements::<f32>()?;
        for (actual, expected) in actual.iter().zip(&expected) {
            assert!((actual - expected).abs() < 1e-6);
        }
    }

    Ok(())
}
// ANCHOR_END: assert_close

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Create the model and the four labeled examples from the XOR tutorial.
    let (model, inputs, targets) = xor_problem()?;

    // Batch a gradient calculation over the four examples. The model is
    // replicated, so every batch item uses the same weights. The inputs
    // and targets are mapped along axis 0, so batch item i sees row i.
    // The axis is named `examples` so that the function can refer to it.
    let (per_example, mean) = batch(
        |(model, input, target)| {
            // Turn the row of this batch item into a one-row matrix,
            // which is the shape that `loss` expects.
            let input = input.expand_dimensions(0)?;
            let target = target.expand_dimensions(0)?;

            // Differentiate the loss of this one example.
            let gradient = differentiate_at(model)
                .with_captures((input, target))
                .gradient(|model, (input, target)| {
                    loss(&model, &input, &target)
                })?;

            // Average each gradient array across all batch items.
            let mean = gradient.clone().try_map_parameters(|gradient| {
                gradient.parallel_reduce(ReductionKind::Mean, "examples")
            })?;

            Ok((gradient, mean))
        },
        (model.clone(), inputs.clone(), targets.clone()),
        (BatchAxis::replicated(), BatchAxis::new(0), BatchAxis::new(0)),
        (BatchAxis::new(0), BatchAxis::replicated()),
        BatchAxisSpecification::named("examples"),
    )?;

    // Print the types of one weight array and of its two gradients.
    println!("hidden.weights: {}", model.hidden.weights.r#type());
    println!("per example:    {}", per_example.hidden.weights.r#type());
    println!("mean:           {}", mean.hidden.weights.r#type());

    // Compute the same gradients with a loop over the examples.
    for example in 0..4 {
        let input = inputs.slice_axis(0, example, example + 1, 1)?;
        let target = targets.slice_axis(0, example, example + 1, 1)?;
        let expected = differentiate_at(model.clone())
            .with_captures((input, target))
            .gradient(|model, (input, target)| loss(&model, &input, &target))?;
        let actual = per_example.clone().try_map_parameters(|gradient| {
            gradient.index_axis(0, example, false)
        })?;
        assert_close(actual, expected)?;
    }

    // Compute the gradient of the loss over all four examples. That loss
    // is the mean of the per-example losses, so its gradient is the mean
    // of the per-example gradients.
    let full = differentiate_at(model)
        .with_captures((inputs, targets))
        .gradient(|model, (inputs, targets)| loss(&model, &inputs, &targets))?;

    // Print the gradients of the first weight, `hidden.weights[0][0]`. Each
    // batch item holds 8 elements, so the first weight of item i sits at 8i.
    let first = per_example.hidden.weights.elements::<f32>()?;
    let first = first.iter().step_by(8).collect::<Vec<_>>();
    println!("per example = {first:.4?}");
    print!("mean = {:.4}, ", mean.hidden.weights.elements::<f32>()?[0]);
    println!("full batch = {:.4}", full.hidden.weights.elements::<f32>()?[0]);
    assert_close(mean, full)?;

    Ok(())
}
// ANCHOR_END: main
