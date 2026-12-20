// ANCHOR: imports
use ryft::xla::{Error, PlacementOptions, Session};
use ryft::{Add, Array, ConvertElementType, DataType, Typed};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Error> {
    // Create a session, which connects this program to the devices that
    // XLA can run on, and a function that copies a host array to a device.
    let session = Session::new()?;
    let place =
        |array: Array| session.place(array, PlacementOptions::default());

    // Create a scalar, a vector and a matrix on the host and copy them to
    // a device. Each constructor takes the data type from the Rust type of
    // the elements.
    let scale = place(Array::scalar(2.0f32)?)?;
    let samples = place(Array::vector(vec![-2.0f32, 0.0, 3.0])?)?;
    let counts = place(Array::matrix(2, 3, vec![1i32, 2, 3, 4, 5, 6])?)?;

    // Print the type of each array, and its elements after copying them
    // back to the host.
    for array in [&scale, &samples, &counts] {
        println!("{} = {}", array.r#type(), array.copy_to_host()?);
    }

    // Read the extents and the elements of the matrix as Rust values.
    // The elements must be read with the Rust type of their data type.
    assert_eq!(counts.r#type().static_dimensions(), Some(vec![2, 3]));
    let elements = counts.copy_to_host()?.elements::<i32>()?;
    assert_eq!(elements, vec![1, 2, 3, 4, 5, 6]);
    match counts.copy_to_host()?.elements::<f32>() {
        Err(error) => println!("{error}"),
        Ok(_) => panic!("`i32` elements should not be read as `f32`"),
    }

    // Add the vector to each row of the matrix. The counts are promoted
    // to `F32`, the data type of the samples.
    let sums = counts.add(&samples)?;
    let host = sums.copy_to_host()?;
    println!("counts + samples: {} = {}", sums.r#type(), host);

    // Add a Rust number. It is converted to the data type of the array
    // first, so 0.7 becomes the integer 0.
    let shifted = &counts + 0.7;
    let host = shifted.copy_to_host()?;
    println!("counts + 0.7: {} = {}", shifted.r#type(), host);

    // Place a rank-0 `F32` array on the same device as the counts.
    // Adding two arrays promotes the counts to `F32` before addition.
    let offset = place(Array::scalar(0.7f32)?)?;
    let promoted = counts.add(&offset)?;
    let host = promoted.copy_to_host()?;
    println!("counts + f32 0.7: {} = {host}", promoted.r#type());

    // Convert the same values to an integer data type, to two 16-bit
    // floating-point data types and to an 8-bit one.
    let values = Array::vector(vec![2.5f32, -2.7, 0.1, 257.0, 70000.0])?;
    let values = place(values)?;
    println!("f32: {}", values.copy_to_host()?);
    let data_types =
        [DataType::I32, DataType::F16, DataType::BF16, DataType::F8E4M3FN];
    for data_type in data_types {
        let converted = values.convert_element_type(data_type)?;
        println!("{}: {}", data_type, converted.copy_to_host()?);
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
    println!("f8e4m3fn + f32: {}", sums.copy_to_host()?);

    Ok(())
}
// ANCHOR_END: main
