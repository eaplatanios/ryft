// ANCHOR: imports
use ryft::{Add, Array, ConvertElementType, DataType, ProgramError, Typed};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), ProgramError> {
    // Create a scalar, a vector and a matrix. Each constructor takes the
    // data type from the Rust type of the elements.
    let scale = Array::scalar(2.0f32)?;
    let samples = Array::vector(vec![-2.0f32, 0.0, 3.0])?;
    let counts = Array::matrix(2, 3, vec![1i32, 2, 3, 4, 5, 6])?;

    // Print the type and the elements of each array.
    for array in [&scale, &samples, &counts] {
        println!("{} = {array}", array.r#type());
    }

    // Read the extents and the elements of the matrix as Rust values.
    // The elements must be read with the Rust type of their data type.
    assert_eq!(counts.r#type().static_dimensions(), Some(vec![2, 3]));
    assert_eq!(counts.elements::<i32>()?, vec![1, 2, 3, 4, 5, 6]);
    match counts.elements::<f32>() {
        Err(error) => println!("{error}"),
        Ok(_) => panic!("`i32` elements should not be read as `f32`"),
    }

    // Add the vector to each row of the matrix. The counts are promoted to
    // `F32`, the data type of the samples.
    let sums = counts.add(&samples)?;
    println!("counts + samples: {} = {}", sums.r#type(), sums);

    // Add a Rust number. It is converted to the data type of the array
    // first, so 0.7 becomes the integer 0.
    let shifted = &counts + 0.7;
    println!("counts + 0.7: {} = {}", shifted.r#type(), shifted);

    // Add a rank-0 `F32` array. Adding two arrays promotes the counts
    // to `F32` before addition.
    let offset = Array::scalar(0.7f32)?;
    let promoted = counts.add(&offset)?;
    println!("counts + f32 0.7: {} = {promoted}", promoted.r#type());

    // Convert the same values to an integer data type, to two 16-bit
    // floating-point data types and to an 8-bit one.
    let values = Array::vector(vec![2.5f32, -2.7, 0.1, 257.0, 70000.0])?;
    println!("f32: {values}");
    let data_types =
        [DataType::I32, DataType::F16, DataType::BF16, DataType::F8E4M3FN];
    for data_type in data_types {
        let converted = values.convert_element_type(data_type)?;
        println!("{data_type}: {converted}");
    }

    // Add the 8-bit values to the original ones. The 8-bit floating-point
    // data types do not promote, so the addition fails.
    let coarse = values.convert_element_type(DataType::F8E4M3FN)?;
    match coarse.add(&values) {
        Err(error) => println!("{error}"),
        Ok(_) => panic!("`f8e4m3fn` and `f32` should not promote"),
    }

    // Convert the 8-bit values to `F32` explicitly before adding them.
    let sums = coarse.convert_element_type(DataType::F32)?.add(&values)?;
    println!("f8e4m3fn + f32: {sums}");

    Ok(())
}
// ANCHOR_END: main
