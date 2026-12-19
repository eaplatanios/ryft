// ANCHOR: imports
use ryft::xla::{Error, PlacementOptions, Session};
use ryft::{Add, Array, ConvertElementType, Mul, Reshape, Sqrt, Typed};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Error> {
    // Create a session, which connects this program to the devices that
    // XLA can run on, and copy three samples and a matrix with two rows to
    // a device.
    let session = Session::new()?;
    let samples = Array::vector(vec![-2.0f32, 0.0, 3.0])?;
    let matrix = Array::matrix(2, 3, vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0])?;
    let (samples, matrix) =
        session.place((samples, matrix), PlacementOptions::default())?;

    // Apply the operations of every family. Each operation runs on the
    // device as soon as the function reaches it. Copy every result to the
    // host to print it.
    for (label, value) in families(&samples, &matrix)? {
        let value_type = value.r#type().to_string();
        println!("{label:<20} {value_type:<9} {}", value.copy_to_host()?);
    }

    // Broadcast the samples across the rows of the matrix, then a rank-0
    // array and a Rust number across all of its elements.
    let scale = Array::scalar(0.5f32)?;
    let scale = session.place(scale, PlacementOptions::default())?;
    let rows = matrix.add(&samples)?.copy_to_host()?;
    let halved = matrix.mul(&scale)?.copy_to_host()?;
    let shifted = (&matrix + 1.0).copy_to_host()?;
    println!("matrix + x           {rows}");
    println!("matrix * 0.5         {halved}");
    println!("matrix + 1           {shifted}");

    // Add a vector with two elements. Its extent does not match the last
    // dimension of the matrix, so the shapes do not broadcast.
    let pair = Array::vector(vec![1.0f32, 2.0])?;
    let pair = session.place(pair, PlacementOptions::default())?;
    match matrix.add(&pair) {
        Err(error) => println!("{error}"),
        Ok(_) => panic!("`f32[2, 3]` and `f32[2]` should not broadcast"),
    }

    // Reshape the pair into a column with one element per row. A column
    // broadcasts across the columns of the matrix.
    let column = pair.reshape([2, 1])?;
    println!("matrix + column      {}", matrix.add(&column)?.copy_to_host()?);

    // Take the square root of integers, which `sqrt` rejects, and then of
    // the same values converted to `F32`.
    let counts = Array::vector(vec![1i32, 4, 9])?;
    let counts = session.place(counts, PlacementOptions::default())?;
    match counts.sqrt() {
        Err(error) => println!("{error}"),
        Ok(_) => panic!("`sqrt` should reject `i32`"),
    }
    let roots = counts.convert_element_type(DataType::F32)?.sqrt()?;
    let roots = roots.copy_to_host()?;
    println!("sqrt(f32(counts))    {roots}");
    assert_eq!(roots.elements::<f32>()?, vec![1.0, 2.0, 3.0]);

    Ok(())
}
// ANCHOR_END: main
