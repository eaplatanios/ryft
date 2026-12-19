// ANCHOR: imports
use ryft::xla::{PlacementOptions, Session};
use ryft::{Array, Ln1p, Mul, ProgramError, Reduce, Sub, differentiate_at};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Create a session, which connects this program to the devices that
    // XLA can run on.
    let session = Session::new()?;

    // Create the signal to differentiate at and the reference signal that
    // it is compared with, and copy both to a device.
    let samples = vec![-2.0f32, 0.0, 3.0];
    let input = Array::vector(samples.clone())?;
    let reference = Array::vector(vec![-1.0f32, 0.0, 1.0])?;
    let (input, reference) =
        session.place((input, reference), PlacementOptions::default())?;

    // Compute the distance and its gradient with respect to the samples.
    // The reference is a capture, which the function reads but which is
    // not differentiated.
    let (value, gradient) = differentiate_at(input.clone())
        .with_captures(reference.clone())
        .value_and_gradient(distance)?;
    let value = value.copy_to_host()?.elements::<f32>()?[0];
    let gradient = gradient.copy_to_host()?.elements::<f32>()?;
    println!("value = {value:.4}");
    println!("gradient = {gradient:.4?}");

    // Compute the gradient alone, which runs the same calculation and
    // discards the value.
    let gradient_only = differentiate_at(input)
        .with_captures(reference.clone())
        .gradient(distance)?;
    let gradient_only = gradient_only.copy_to_host()?.elements::<f32>()?;
    assert_eq!(gradient_only, gradient);

    // Estimate each partial derivative with a central finite difference,
    // which evaluates the function at two points around each sample.
    let step = 1e-2f32;
    let mut estimate = Vec::new();
    for index in 0..samples.len() {
        let mut above = samples.clone();
        let mut below = samples.clone();
        above[index] += step;
        below[index] -= step;
        let (above, below) = session.place(
            (Array::vector(above)?, Array::vector(below)?),
            PlacementOptions::default(),
        )?;
        let above = distance(above, reference.clone())?.copy_to_host()?;
        let below = distance(below, reference.clone())?.copy_to_host()?;
        let difference =
            above.elements::<f32>()?[0] - below.elements::<f32>()?[0];
        estimate.push(difference / (2.0 * step));
    }
    println!("finite difference = {estimate:.4?}");

    // Compare both with the exact values, ln(6) and (-1/3, 0, 2/3).
    assert!((value - 6.0f32.ln()).abs() < 1e-6);
    let exact = [-1.0f32 / 3.0, 0.0, 2.0 / 3.0];
    assert_eq!(gradient.len(), exact.len());
    assert_eq!(estimate.len(), exact.len());
    for ((gradient, estimate), exact) in
        gradient.iter().zip(&estimate).zip(exact)
    {
        assert!((gradient - exact).abs() < 1e-6);
        assert!((estimate - exact).abs() < 1e-3);
    }

    Ok(())
}
// ANCHOR_END: main
