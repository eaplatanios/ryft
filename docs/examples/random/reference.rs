// ANCHOR: imports
use ryft::{
    Array, ArrayType, DataType, Dropout, ProgramError, Random, RandomAlgorithm,
};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), ProgramError> {
    // Create a random state for the ThreeFry algorithm. The state is an
    // ordinary `u64` array that holds a key, 42, and a counter, 0.
    let state = Array::from_elements(
        RandomAlgorithm::ThreeFry.state_type(),
        &[42u64, 0],
    )?;
    println!("state = {state}");

    // Split the state into three fresh states, one for each use below. The
    // split also returns the advanced parent state.
    let (state, keys) = state.split_rng_key(3)?;
    let [samples_key, layers_key, dropout_key] = &keys[..] else {
        unreachable!("`split_rng_key(3)` returns three states");
    };
    println!("samples key = {samples_key}, advanced state = {state}");

    // Draw two samples, passing the state that the first draw returns to
    // the second draw.
    let sample_type = ArrayType::new_static(DataType::F32, [3]);
    let (next, first) = samples_key.random_uniform(&sample_type)?;
    println!("first = {first}, next state = {next}");
    let (next, second) = next.random_uniform(&sample_type)?;
    println!("second = {second}, next state = {next}");

    // Draw again from the samples key, which reproduces the first sample.
    let (_, again) = samples_key.random_uniform(&sample_type)?;
    println!("again = {again}");
    assert_eq!(again, first);

    // Initialize two layers from the same key by mistake. Both draws start
    // from the same state, so the two layers get the same weights.
    let weights_type = ArrayType::new_static(DataType::F32, [2]);
    let (_, layer_1) = layers_key.random_normal(&weights_type)?;
    let (_, layer_2) = layers_key.random_normal(&weights_type)?;
    println!("reused key: {layer_1} and {layer_2}");
    assert_eq!(layer_1, layer_2);

    // Split a fresh state into one state per layer instead. The advanced
    // state of the first split is fresh. `layers_key` is not, because a
    // split of it would start from the key and counter of the draws above.
    let (_, layer_keys) = state.split_rng_key(2)?;
    let (_, layer_1) = layer_keys[0].random_normal(&weights_type)?;
    let (_, layer_2) = layer_keys[1].random_normal(&weights_type)?;
    println!("split keys: {layer_1} and {layer_2}");
    assert_ne!(layer_1, layer_2);

    // Drop each element of a matrix of ones with probability 0.5 and scale
    // the kept elements by 2, so that the expected value of every element
    // stays 1. Pass the advanced state to draw the next mask.
    let activations = Array::matrix(2, 4, vec![1.0f32; 8])?;
    let (dropped, next) = activations.dropout(0.5, Some(dropout_key))?;
    println!("dropout = {dropped}");
    let (dropped, _) = activations.dropout(0.5, next.as_ref())?;
    println!("dropout with the next state = {dropped}");

    // Apply dropout twice without a state. Both calls apply the same mask.
    let (unseeded, _) = activations.dropout(0.5, None)?;
    let (unseeded_again, _) = activations.dropout(0.5, None)?;
    println!("dropout without a state = {unseeded}");
    assert_eq!(unseeded, unseeded_again);

    Ok(())
}
// ANCHOR_END: main
