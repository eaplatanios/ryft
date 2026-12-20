// ANCHOR: imports
use ryft::StopGradient;
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Create the two signals. Only the middle samples agree.
    let samples = Array::vector(vec![-2.0f32, 0.0, 3.0])?;
    let reference = Array::vector(vec![-1.0f32, 0.0, 1.0])?;

    // Differentiate with respect to both signals. The input is a pair,
    // so the gradient is a pair too.
    let (_, reference_gradient) =
        differentiate_at((samples.clone(), reference.clone()))
            .gradient(|(samples, reference)| distance(samples, reference))?;
    let reference_gradient = reference_gradient.elements::<f32>()?;
    println!("reference gradient = {reference_gradient:.4?}");

    // Stop the gradient of the reference inside the function. The value
    // is unchanged, but no derivative flows through the reference.
    let (_, reference_gradient) =
        differentiate_at((samples.clone(), reference.clone())).gradient(
            |(samples, reference)| {
                distance(samples, reference.stop_gradient()?)
            },
        )?;
    let reference_gradient = reference_gradient.elements::<f32>()?;
    println!("stopped reference gradient = {reference_gradient:.4?}");
    assert_eq!(reference_gradient, vec![0.0, 0.0, 0.0]);

    // Return the energy next to the distance as auxiliary output, which is
    // computed in the same call and is not differentiated. Rust cannot infer
    // the type of the auxiliary output from the closure, so name it.
    let ((_, auxiliary), _): ((Array, Array), Array) =
        differentiate_at(samples.clone())
            .with_captures(reference.clone())
            .with_auxiliary_output()
            .value_and_gradient(
                |samples, reference| -> Result<_, ProgramError> {
                    let energy = energy(samples.sub(&reference)?)?;
                    Ok((energy.ln_1p()?, energy))
                },
            )?;
    println!("energy = {:.4}", auxiliary.elements::<f32>()?[0]);
    assert_eq!(auxiliary.elements::<f32>()?, vec![5.0]);

    // Ask for the gradient of a function whose output is not a scalar.
    let error = differentiate_at(samples)
        .with_captures(reference)
        .gradient(|samples, reference| samples.sub(&reference))
        .unwrap_err();
    println!("error: {error}");

    Ok(())
}
// ANCHOR_END: main
