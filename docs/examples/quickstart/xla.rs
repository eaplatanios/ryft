// ANCHOR: imports
use ryft::xla::{CompilationOptions, PlacementOptions, Session, jit};
use ryft::{
    Array, ArrayType, BatchAxis, DataType, Mul, ProgramError, RandomAlgorithm,
    RandomState, Reduce, Sub, Typed, batch, differentiate_at,
};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Create a session to access the devices available to XLA. Use the
    // default placement to put the arrays on the first device.
    let session = Session::new()?;
    let placement = PlacementOptions::default();

    // Create arrays from Rust data and copy them to a device.
    let features = Array::matrix(4, 3, FEATURES.concat())?;
    let targets = Array::vector(TARGETS.to_vec())?;
    let (features, targets) =
        session.place((features, targets), placement.clone())?;
    println!("features: {}", features.r#type());
    println!(
        "targets: {} = {:?}",
        targets.r#type(),
        targets.copy_to_host()?.elements::<f32>()?
    );

    // Split a random state into two independent states, one for each set of
    // weights. ThreeFry starts with the key 42 and the counter 0.
    let state = RandomState::from_seed(RandomAlgorithm::ThreeFry, 42)?;
    let state = session.place(state, placement.clone())?;
    let (_, [initial, other]) = state.split()?;

    // Draw the weights from a standard normal distribution. A draw consumes its
    // state, so keep a clone to replay it.
    let weights_type = ArrayType::new_static(DataType::F32, [3]);
    let replay = initial.clone();
    let (_, weights) = initial.random_normal(&weights_type)?;
    let host_weights = weights.copy_to_host()?;
    println!("weights = {:.4?}", host_weights.elements::<f32>()?);
    let (_, again) = replay.random_normal(&weights_type)?;
    assert_eq!(again.copy_to_host()?, host_weights);

    // Call the function with an example that has two features instead of
    // three. The product cannot pair the elements, so the call returns a
    // typed error instead of panicking.
    let short = (Array::vector(vec![1.0f32, 2.0])?, Array::scalar(1.0f32)?);
    let short = session.place(short, placement.clone())?;
    match squared_error(weights.clone(), short) {
        Err(ProgramError::Type(error)) => println!("rejected: {error}"),
        result => panic!("expected a type error but got {result:?}"),
    }

    // Give the model a single feature. Broadcasting pairs that feature
    // with every weight, so this call succeeds.
    let single = (Array::vector(vec![1.0f32])?, Array::scalar(1.0f32)?);
    let single = session.place(single, placement.clone())?;
    let broadcast = squared_error(weights.clone(), single)?.copy_to_host()?;
    println!("broadcast loss = {:.4?}", broadcast.elements::<f32>()?);

    // Differentiate the loss of the first example with respect to the
    // weights. The example is a capture, so it gets no gradient.
    let first =
        (Array::vector(FEATURES[0].to_vec())?, Array::scalar(TARGETS[0])?);
    let first = session.place(first, placement.clone())?;
    let (loss, gradient) = differentiate_at(weights.clone())
        .with_captures(first)
        .value_and_gradient(squared_error)?;
    let gradient = gradient.copy_to_host()?.elements::<f32>()?;
    println!("loss = {:.4?}", loss.copy_to_host()?.elements::<f32>()?);
    println!("gradient = {gradient:.4?}");

    // Batch the function over the leading axis of the features and the
    // targets. The weights are replicated, so every example uses them.
    let losses = batch(
        |(weights, example)| squared_error(weights, example),
        (weights.clone(), (features.clone(), targets.clone())),
        (BatchAxis::replicated(), BatchAxis::new(0)),
        BatchAxis::new(0),
        None,
    )?;
    let losses = losses.copy_to_host()?.elements::<f32>()?;
    println!("losses = {losses:.4?}");

    // ANCHOR: compile
    // Compile the batched function for one device. Nothing is compiled
    // until the first call supplies the input types.
    let options = CompilationOptions::new(session.mesh([])?);
    let compiled = jit::<_, (ArrayType, (ArrayType, ArrayType)), ArrayType, _>(
        |(), (weights, example)| {
            let losses = batch(
                |(weights, example)| squared_error(weights, example),
                (weights, example),
                (BatchAxis::replicated(), BatchAxis::new(0)),
                BatchAxis::new(0),
                None,
            )?;
            Ok(losses)
        },
        &session,
        options,
    );

    // Run the compiled function with the weights from above and then with
    // weights drawn from the second state. Both calls have the same input
    // types, so the second call reuses the executable.
    let (_, other_weights) = other.random_normal(&weights_type)?;
    let mut outputs = Vec::new();
    for weights in [weights, other_weights] {
        let example = (features.clone(), targets.clone());
        let output = compiled.execute((), (weights, example))?;
        let output = output.copy_to_host()?.elements::<f32>()?;
        println!("compiled losses = {output:.4?}");
        outputs.push(output);
    }

    // Check that both calls returned one loss per example and the first
    // call agrees with the eager computation.
    assert_eq!(losses.len(), FEATURES.len());
    assert_eq!(outputs[0].len(), losses.len());
    assert_eq!(outputs[1].len(), losses.len());
    for (output, loss) in outputs[0].iter().zip(&losses) {
        assert!((output - loss).abs() < 1e-5);
    }

    // Check that the second call found the first call's executable.
    let statistics = compiled.statistics();
    println!(
        "dispatch misses = {}, hits = {}",
        statistics.dispatch_misses, statistics.dispatch_hits
    );
    assert_eq!((statistics.dispatch_misses, statistics.dispatch_hits), (1, 1));
    // ANCHOR_END: compile

    Ok(())
}
// ANCHOR_END: main
