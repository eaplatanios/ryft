// ANCHOR: imports
use ryft::{Array, kernel};
// ANCHOR_END: imports

// ANCHOR: kernel
#[kernel]
fn square_samples(
    #[input(data_type = F32, rank = 1)] samples: &Array,
    #[output(
        data_type = F32,
        shape = [samples.shape()[0]],
        tile = [2],
        boundary = masked
    )]
    squares: &mut Array,
) {
    // Get the index of the output tile that this run of the body computes.
    let [i] = squares.tile_index();

    // Load the matching tile of the input. A position past the end of
    // `samples` reads as 0.
    let tiles = samples.tiles([2]).pad(0.0);
    let tile = tiles.load([i]);

    // Store the squares. The `masked` boundary skips a write past the end
    // of `squares`.
    squares.store(tile * tile);
}
// ANCHOR_END: kernel

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Create five samples, so that the last tile of two is only half full.
    let samples = Array::vector(vec![-2.0f32, 1.0, 3.0, -4.0, 5.0])?;

    // Call the kernel like a function. It runs on the host and returns the
    // output array.
    let squares = square_samples(&samples)?;
    assert_eq!(squares.elements::<f32>()?, vec![4.0, 1.0, 9.0, 16.0, 25.0]);

    Ok(())
}
// ANCHOR_END: main
