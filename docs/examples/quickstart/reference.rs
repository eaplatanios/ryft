// ANCHOR: imports
use ryft::{
    Array, ArrayType, BatchAxis, DataType, Mul, ProgramError, RandomAlgorithm,
    RandomState, Reduce, Sub, Typed, batch, differentiate_at,
};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // ANCHOR: arrays
    // Create arrays from Rust data. The type of an array combines its data
    // type with its shape, and its elements are stored in row-major order.
    let features = Array::matrix(4, 3, FEATURES.concat())?;
    let targets = Array::vector(TARGETS.to_vec())?;
    println!("features: {}", features.r#type());
    println!(
        "targets: {} = {:?}",
        targets.r#type(),
        targets.elements::<f32>()?
    );
    // ANCHOR_END: arrays

    // ANCHOR: random
    // Split a random state into two independent states, one for each set of
    // weights. ThreeFry starts with the key 42 and the counter 0.
    let state = RandomState::from_seed(RandomAlgorithm::ThreeFry, 42)?;
    let (_, [initial, other]) = state.split()?;

    // Draw the weights from a standard normal distribution. A draw consumes its
    // state, so keep a clone to replay it.
    let weights_type = ArrayType::new_static(DataType::F32, [3]);
    let replay = initial.clone();
    let (_, weights) = initial.random_normal(&weights_type)?;
    println!("weights = {:.4?}", weights.elements::<f32>()?);
    assert_eq!(replay.random_normal(&weights_type)?.1, weights);
    assert_ne!(other.random_normal(&weights_type)?.1, weights);
    // ANCHOR_END: random

    // ANCHOR: error
    // Call the function with an example that has two features instead of
    // three. The product cannot pair the elements, so the call returns a
    // typed error instead of panicking.
    let short = (Array::vector(vec![1.0f32, 2.0])?, Array::scalar(1.0f32)?);
    match squared_error(weights.clone(), short) {
        Err(ProgramError::Type(error)) => println!("rejected: {error}"),
        result => panic!("expected a type error but got {result:?}"),
    }

    // Give the model a single feature. Broadcasting pairs that feature
    // with every weight, so this call succeeds.
    let single = (Array::vector(vec![1.0f32])?, Array::scalar(1.0f32)?);
    let broadcast = squared_error(weights.clone(), single)?;
    println!("broadcast loss = {:.4?}", broadcast.elements::<f32>()?);
    // ANCHOR_END: error

    // ANCHOR: gradient
    // Differentiate the loss of the first example with respect to the
    // weights. The example is a capture, so it gets no gradient.
    let first =
        (Array::vector(FEATURES[0].to_vec())?, Array::scalar(TARGETS[0])?);
    let (loss, gradient) = differentiate_at(weights.clone())
        .with_captures(first)
        .value_and_gradient(squared_error)?;
    println!("loss = {:.4?}", loss.elements::<f32>()?);
    println!("gradient = {:.4?}", gradient.elements::<f32>()?);
    // ANCHOR_END: gradient

    // Check the gradient against the formula 2 (w · x - y) x.
    let w = weights.elements::<f32>()?;
    let x = FEATURES[0];
    let gradient = gradient.elements::<f32>()?;
    assert_eq!(w.len(), x.len());
    assert_eq!(gradient.len(), x.len());
    let error = w.iter().zip(x).map(|(w, x)| w * x).sum::<f32>() - TARGETS[0];
    for (gradient, x) in gradient.iter().zip(x) {
        assert!((gradient - 2.0 * error * x).abs() < 1e-5);
    }

    // ANCHOR: batch
    // Batch the function over the leading axis of the features and the
    // targets. The weights are replicated, so every example uses them.
    let losses = batch(
        |(weights, example)| squared_error(weights, example),
        (weights.clone(), (features, targets)),
        (BatchAxis::replicated(), BatchAxis::new(0)),
        BatchAxis::new(0),
        None,
    )?;
    let losses = losses.elements::<f32>()?;
    println!("losses = {losses:.4?}");

    // Compare with a loop that calls the function once per example.
    assert_eq!(losses.len(), FEATURES.len());
    for (index, loss) in losses.iter().enumerate() {
        let features = Array::vector(FEATURES[index].to_vec())?;
        let example = (features, Array::scalar(TARGETS[index])?);
        let expected = squared_error(weights.clone(), example)?;
        assert!((loss - expected.elements::<f32>()?[0]).abs() < 1e-6);
    }
    // ANCHOR_END: batch

    Ok(())
}
// ANCHOR_END: main
