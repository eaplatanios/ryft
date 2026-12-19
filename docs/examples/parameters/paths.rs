// ANCHOR: imports
use ryft::{
    Array, ArrayOperations, DotDimensionNumbers, Parameter, Parameterized,
    ProgramError, ReductionKind, Typed, differentiate_at,
};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Create the two-layer XOR model whose fields we will visit.
    let (model, inputs, targets) = xor_problem()?;

    // List the leaves of the model. Each path starts at the whole model, `$`,
    // and names one field on each level.
    println!("{} leaves", model.parameter_count());
    for (path, leaf) in model.named_parameters() {
        println!("{:<16} {}", path.to_string(), leaf.r#type());
    }

    // Compute the loss and its gradients. The gradients form another `Mlp`
    // with one array for each leaf of the model.
    let (_, gradients) = differentiate_at(model.clone())
        .with_captures((inputs, targets))
        .value_and_gradient(|model, (inputs, targets)| {
            loss(&model, &inputs, &targets)
        })?;
    assert!(gradients.parameter_paths().eq(model.parameter_paths()));

    // Map every gradient array to its largest magnitude. The result is an
    // `Mlp<f32>`, so each number sits at the path of its array.
    let magnitudes = gradients.try_map_parameters(|gradient| {
        let elements = gradient.elements::<f32>()?;
        let largest = elements.iter().fold(0.0f32, |m, e| m.max(e.abs()));
        Ok::<f32, ProgramError>(largest)
    })?;
    for (path, magnitude) in magnitudes.named_parameters() {
        println!("{:<16} {magnitude:.4}", path.to_string());
    }
    assert_eq!(magnitudes.output.bias, 0.0);

    Ok(())
}
// ANCHOR_END: main
