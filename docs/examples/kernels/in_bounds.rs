// ANCHOR: kernel
#[kernel]
fn square_samples(
    #[input(data_type = F32, rank = 1)] samples: &Array,
    #[output(
        data_type = F32,
        shape = [samples.shape()[0]],
        tile = [2],
        boundary = in_bounds
    )]
    squares: &mut Array,
) {
    // Get the index of the output tile that this run of the body computes.
    let [i] = squares.tile_index();

    // Load the matching tile of the input. A position past the end of
    // `samples` reads as 0.
    let tiles = samples.tiles([2]).pad(0.0);
    let tile = tiles.load([i]);

    // Store the squares. The `in_bounds` boundary promises that no write
    // falls past the end of `squares`.
    squares.store(tile * tile);
}
// ANCHOR_END: kernel

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Call the kernel with five samples. They leave the third tile half
    // outside the output, which `in_bounds` does not allow.
    let five = Array::vector(vec![-2.0f32, 1.0, 3.0, -4.0, 5.0])?;
    let Err(error) = square_samples(&five) else {
        return Err("five samples cannot fill whole tiles of two".into());
    };
    println!("{error}");

    // Call it with six samples. They fill three whole tiles, so the same
    // kernel runs.
    let six = Array::vector(vec![-2.0f32, 1.0, 3.0, -4.0, 5.0, -2.0])?;
    assert_eq!(
        square_samples(&six)?.elements::<f32>()?,
        vec![4.0, 1.0, 9.0, 16.0, 25.0, 4.0]
    );

    Ok(())
}
// ANCHOR_END: main
