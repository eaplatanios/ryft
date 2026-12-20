// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Create the signal to differentiate and the reference to hold fixed.
    let samples = Array::vector(vec![-2.0f32, 0.0, 3.0])?;
    let reference = Array::vector(vec![-1.0f32, 0.0, 1.0])?;

    // Compute the distance together with its derivative in the direction
    // that moves every sample up by the same amount.
    let direction = Array::vector(vec![1.0f32, 1.0, 1.0])?;
    let (value, derivative) = differentiate_at(samples.clone())
        .with_captures(reference.clone())
        .jvp(direction, distance)?;
    let value = value.elements::<f32>()?[0];
    let derivative = derivative.elements::<f32>()?[0];
    println!("jvp: value = {value:.4}, derivative = {derivative:.4}");
    assert!((derivative - 1.0 / 3.0).abs() < 1e-6);

    // Linearize the distance once and apply the resulting linear map
    // to two directions, each of which moves a single sample.
    let (_, pushforward) = differentiate_at(samples.clone())
        .with_captures(reference.clone())
        .linearize(distance)?;
    let first = Array::vector(vec![1.0f32, 0.0, 0.0])?;
    let last = Array::vector(vec![0.0f32, 0.0, 1.0])?;
    let first = pushforward.apply(first)?.elements::<f32>()?[0];
    let last = pushforward.apply(last)?.elements::<f32>()?[0];
    println!("linearize: first = {first:.4}, last = {last:.4}");
    assert!((first + 1.0 / 3.0).abs() < 1e-6);
    assert!((last - 2.0 / 3.0).abs() < 1e-6);

    // Pull a weight on the distance back to the samples.
    // A weight of one gives the gradient.
    let (_, pullback) =
        differentiate_at(samples).with_captures(reference).vjp(distance)?;
    for weight in [1.0f32, 3.0] {
        let cotangent = pullback.apply_materialized(Array::scalar(weight)?)?;
        let cotangent = cotangent.elements::<f32>()?;
        println!("vjp: {weight:.1} -> {cotangent:.4?}");
        assert!((cotangent[2] - weight * 2.0 / 3.0).abs() < 1e-6);
    }

    Ok(())
}
// ANCHOR_END: main
