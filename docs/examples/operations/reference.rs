// ANCHOR: imports
use ryft::{Add, Array, ConvertElementType, Mul, Reshape, Sqrt, Typed};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), ProgramError> {
    // Create three samples and a matrix with two rows.
    let samples = Array::vector(vec![-2.0f32, 0.0, 3.0])?;
    let matrix = Array::matrix(2, 3, vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0])?;

    // Apply the operations of every family and print their results.
    for (label, value) in families(&samples, &matrix)? {
        let value_type = value.r#type().to_string();
        println!("{label:<20} {value_type:<9} {value}");
    }

    // Broadcast the samples across the rows of the matrix, then a rank-0
    // array and a Rust number across all of its elements.
    let rows = matrix.add(&samples)?;
    let halved = matrix.mul(&Array::scalar(0.5f32)?)?;
    let shifted = &matrix + 1.0;
    println!("matrix + x           {rows}");
    println!("matrix * 0.5         {halved}");
    println!("matrix + 1           {shifted}");

    // Add a vector with two elements. Its extent does not match the last
    // dimension of the matrix, so the shapes do not broadcast.
    let pair = Array::vector(vec![1.0f32, 2.0])?;
    match matrix.add(&pair) {
        Err(error) => println!("{error}"),
        Ok(_) => panic!("`f32[2, 3]` and `f32[2]` should not broadcast"),
    }

    // Reshape the pair into a column with one element per row. A column
    // broadcasts across the columns of the matrix.
    let column = pair.reshape([2, 1])?;
    println!("matrix + column      {}", matrix.add(&column)?);

    // Take the square root of integers, which `sqrt` rejects, and then of
    // the same values converted to `F32`.
    let counts = Array::vector(vec![1i32, 4, 9])?;
    match counts.sqrt() {
        Err(error) => println!("{error}"),
        Ok(_) => panic!("`sqrt` should reject `i32`"),
    }
    let roots = counts.convert_element_type(DataType::F32)?.sqrt()?;
    println!("sqrt(f32(counts))    {roots}");
    assert_eq!(roots.elements::<f32>()?, vec![1.0, 2.0, 3.0]);

    Ok(())
}
// ANCHOR_END: main
