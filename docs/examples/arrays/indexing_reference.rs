// ANCHOR: imports
use ryft::{
    Array, Concatenate, GatherMode, GatherOptions, Indexing, ProgramError,
    Reshape, ScatterMode, ScatterOptions, Slice, Typed, index,
};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), ProgramError> {
    // Create a matrix with three rows of four elements, numbered 0 to 11
    // in row-major order.
    let matrix = Array::matrix(3, 4, (0..12).collect::<Vec<i32>>())?;
    println!("matrix: {} = {}", matrix.r#type(), matrix);

    // Read a row, two columns and every other element of the last row.
    // `GatherOptions::new()` promises that every index is in bounds.
    let options = GatherOptions::new();
    for (name, selection) in [
        ("[1]", matrix.at(&index![1]).get(&options)?),
        ("[.., 1..3]", matrix.at(&index![.., 1..3]).get(&options)?),
        ("[-1, .. by 2]", matrix.at(&index![-1, .. by 2]).get(&options)?),
    ] {
        println!("{}: {} = {}", name, selection.r#type(), selection);
    }

    // Slice the same two columns with explicit starts, limits and strides.
    let columns = matrix.slice(&[0, 1], &[3, 3], &[1, 1])?;
    assert_eq!(columns, matrix.at(&index![.., 1..3]).get(&options)?);

    // Regroup the twelve elements into four rows of three.
    let regrouped = matrix.reshape([4usize, 3])?;
    println!("reshape: {} = {}", regrouped.r#type(), regrouped);

    // Add a vector to every row, and then append it as a fourth row.
    let offsets = Array::vector(vec![10i32, 20, 30, 40])?;
    let shifted = &matrix + &offsets;
    println!("+ offsets: {} = {}", shifted.r#type(), shifted);
    let row = offsets.reshape([1usize, 4])?;
    let extended = matrix.concatenate_with([&row], 0)?;
    println!("append: {} = {}", extended.r#type(), extended);

    // Gather rows 0, -1 and 3. Row -1 is the last row, and row 3 is out of
    // bounds, so the mode decides what the third row of the result holds.
    let rows = Array::vector(vec![0i32, -1, 3])?;
    let clip = options.clone().with_mode(GatherMode::Clip);
    let clipped = matrix.at(&index![&rows]).get(&clip)?;
    println!("gather, clip: {clipped}");
    let fill = Some(Box::new(Array::scalar(-1i32)?));
    let fill = options.clone().with_mode(GatherMode::Fill { value: fill });
    let filled = matrix.at(&index![&rows]).get(&fill)?;
    println!("gather, fill: {filled}");

    // Add 1 to the first element of the same rows. Dropping skips the
    // out-of-bounds update, and clipping adds it to the last row.
    let one = Array::scalar(1i32)?;
    for mode in [ScatterMode::Drop, ScatterMode::Clip] {
        let options = ScatterOptions::new().with_mode(mode);
        let updated = matrix.at(&index![&rows, 0]).add(&one, &options)?;
        println!("scatter, {mode}: {updated}");
    }

    // Read row 3 while promising that every index is in bounds. A host
    // integer is checked before the read, so the promise fails.
    match matrix.at(&index![3]).get(&options) {
        Err(error) => println!("{error}"),
        Ok(_) => panic!("row 3 should be out of bounds"),
    }

    Ok(())
}
// ANCHOR_END: main
