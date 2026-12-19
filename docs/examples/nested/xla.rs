// ANCHOR: imports
use ryft::xla::{PlacementOptions, Session};
use ryft::{
    Array, BatchAxis, Ln1p, Mul, ProgramError, Reduce, ReductionKind, Sub,
    Typed, batch, differentiate_at,
};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Create a session, which connects this program to the devices that
    // XLA can run on.
    let session = Session::new()?;

    // Differentiate ln(1 + x²) once, twice and three times at x = 2. Each
    // inner gradient runs on the values that the outer one passes in.
    let x = Array::scalar(2.0f32)?;
    let x = session.place(x, PlacementOptions::default())?;
    let first = differentiate_at(x.clone()).gradient(log_energy)?;
    let second = differentiate_at(x.clone()).gradient(|x| {
        differentiate_at(x).gradient(log_energy).map_err(ProgramError::from)
    })?;
    let third = differentiate_at(x).gradient(|x| {
        differentiate_at(x)
            .gradient(|x| {
                differentiate_at(x)
                    .gradient(log_energy)
                    .map_err(ProgramError::from)
            })
            .map_err(ProgramError::from)
    })?;
    let first = first.copy_to_host()?.elements::<f32>()?[0];
    let second = second.copy_to_host()?.elements::<f32>()?[0];
    let third = third.copy_to_host()?.elements::<f32>()?[0];
    println!("first = {first:.4}, second = {second:.4}, third = {third:.4}");
    assert!((first - 0.8).abs() < 1e-6);
    assert!((second + 0.24).abs() < 1e-6);
    assert!((third - 0.064).abs() < 1e-6);

    // Compute one gradient of the distance per signal with respect to the
    // shared reference. The signals are mapped along axis 0 and the
    // reference is replicated, so every batch item uses the same reference.
    let signals = Array::matrix(2, 3, vec![-2.0f32, 0.0, 3.0, 1.0, 2.0, 2.0])?;
    let reference = Array::vector(vec![-1.0f32, 0.0, 1.0])?;
    let (signals, reference) =
        session.place((signals, reference), PlacementOptions::default())?;
    let per_signal = batch(
        |(signal, reference)| {
            Ok(differentiate_at(reference)
                .with_captures(signal)
                .gradient(|reference, signal| distance(signal, reference))?)
        },
        (signals.clone(), reference.clone()),
        (BatchAxis::new(0), BatchAxis::replicated()),
        BatchAxis::new(0),
        None,
    )?;
    let per_signal = per_signal.copy_to_host()?;
    let elements = per_signal.elements::<f32>()?;
    println!("per signal: {} = {elements:.4?}", per_signal.r#type());

    // Compute the gradient of the mean distance instead, which batches the
    // distance inside the differentiated function.
    let mean = differentiate_at(reference).with_captures(signals).gradient(
        |reference, signals| {
            let distances = batch(
                |(signal, reference)| distance(signal, reference),
                (signals, reference),
                (BatchAxis::new(0), BatchAxis::replicated()),
                BatchAxis::new(0),
                None,
            )?;
            distances.reduce(&[0], ReductionKind::Mean)
        },
    )?;
    let mean = mean.copy_to_host()?;
    let expected = mean.elements::<f32>()?;
    println!("mean: {} = {expected:.4?}", mean.r#type());

    // Check that averaging the two gradients gives the gradient of the mean.
    let average = per_signal.reduce(&[0], ReductionKind::Mean)?;
    let actual = average.elements::<f32>()?;
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(&expected) {
        assert!((actual - expected).abs() < 1e-6);
    }

    Ok(())
}
// ANCHOR_END: main
