// ANCHOR: imports
use ryft::xla::{Error, PlacementOptions, Session};
use ryft::{Array, ArrayType, DataType, Dropout, RandomAlgorithm, RandomState};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Error> {
    // Create a session, which connects this program to the devices that
    // XLA can run on.
    let session = Session::new()?;

    // Seed the ThreeFry generator. The state holds a key, 42, and a counter, 0,
    // in an array of two `u64` values.
    let state = RandomState::from_seed(RandomAlgorithm::ThreeFry, 42)?;
    println!("state = {}", state.value());

    // Copy the state to a device so the draws run there.
    let state = session.place(state, PlacementOptions::default())?;

    // Split the state into three fresh states, one for each use below. The
    // split also returns the advanced parent state.
    let (state, [samples, layers, dropout]) = state.split()?;
    println!(
        "sample state = {}, advanced state = {}",
        samples.value().copy_to_host()?,
        state.value().copy_to_host()?,
    );

    // Draw two vectors of samples. Keep a clone of the starting state for
    // replay and pass the advanced state to the second draw.
    let sample_type = ArrayType::new_static(DataType::F32, [3]);
    let replay = samples.clone();
    let (next, first) = samples.random_uniform(&sample_type)?;
    let first = first.copy_to_host()?;
    println!("first = {first}, next state = {}", next.value().copy_to_host()?);
    let (next, second) = next.random_uniform(&sample_type)?;
    let second = second.copy_to_host()?;
    println!(
        "second = {second}, next state = {}",
        next.value().copy_to_host()?
    );

    // Replay the first draw with the saved state.
    let (_, again) = replay.random_uniform(&sample_type)?;
    let again = again.copy_to_host()?;
    println!("again = {again}");
    assert_eq!(again, first);

    // Initialize two layers from a state and its clone. Both draws start from
    // the same key and counter, so the layers get the same weights.
    let weights_type = ArrayType::new_static(DataType::F32, [2]);
    let (_, layer_1) = layers.clone().random_normal(&weights_type)?;
    let (_, layer_2) = layers.random_normal(&weights_type)?;
    let (layer_1, layer_2) = (layer_1.copy_to_host()?, layer_2.copy_to_host()?);
    println!("cloned state: {layer_1} and {layer_2}");
    assert_eq!(layer_1, layer_2);

    // Split the advanced parent state so each layer gets its own key.
    let (_, [left, right]) = state.split()?;
    let (_, layer_1) = left.random_normal(&weights_type)?;
    let (_, layer_2) = right.random_normal(&weights_type)?;
    let (layer_1, layer_2) = (layer_1.copy_to_host()?, layer_2.copy_to_host()?);
    println!("split states: {layer_1} and {layer_2}");
    assert_ne!(layer_1, layer_2);

    // Drop each element of a matrix of ones with probability 0.5 and scale
    // the kept elements by 2, so that the expected value of every element
    // stays 1. Pass the advanced state to draw the next mask.
    let activations = Array::matrix(2, 4, vec![1.0f32; 8])?;
    let activations =
        session.place(activations, PlacementOptions::default())?;
    let (dropped, next) = activations.dropout(0.5, Some(dropout))?;
    println!("dropout = {}", dropped.copy_to_host()?);
    let (dropped, _) = activations.dropout(0.5, next)?;
    println!("dropout with the next state = {}", dropped.copy_to_host()?);

    // Apply dropout twice without a state. Both calls apply the same mask.
    let (unseeded, _) = activations.dropout(0.5, None)?;
    let (unseeded_again, _) = activations.dropout(0.5, None)?;
    let unseeded = unseeded.copy_to_host()?;
    println!("dropout without a state = {unseeded}");
    assert_eq!(unseeded, unseeded_again.copy_to_host()?);

    Ok(())
}
// ANCHOR_END: main
