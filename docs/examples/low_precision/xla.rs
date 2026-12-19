// ANCHOR: imports
use ryft::xla::{Error, PlacementOptions, Session};
use ryft::{
    Accuracy, Array, BlockDequantize, BlockQuantize, ConvertElementType,
    DataType, Dot, DotDimensionNumbers, Exp, ReducePrecision, Typed,
};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Error> {
    // Create a session, which connects this program to the devices that
    // XLA can run on, and a function that copies a host array to a device.
    let session = Session::new()?;
    let place =
        |array: Array| session.place(array, PlacementOptions::default());

    // Create samples that lie in the range of normal values of every data
    // type below.
    let samples = place(Array::vector(vec![
        0.1f32,
        1.0 / 3.0,
        std::f32::consts::E,
        100.0,
        300.7,
    ])?)?;

    // Narrow the samples to each data type, widen them back to `F32`, which
    // is exact, and measure the largest relative error. Rounding to the
    // nearest value keeps it within 2^-(m + 1) for m mantissa bits.
    let data_types = [
        (DataType::F16, 10),
        (DataType::BF16, 7),
        (DataType::F8E4M3FN, 3),
        (DataType::F8E5M2, 2),
    ];
    for (data_type, mantissa_bits) in data_types {
        let narrowed = samples
            .convert_element_type(data_type)?
            .convert_element_type(DataType::F32)?;
        let error = max_relative_error(&narrowed, &samples)?;
        let error = error.copy_to_host()?.elements::<f32>()?[0];
        let bound = 0.5f32.powi(mantissa_bits + 1);
        println!("{data_type}: error {error:.3e}, bound {bound:.3e}");
        assert!(error <= bound);
    }

    // Round the samples to 8 exponent bits and 7 mantissa bits, the format
    // of `BF16`, while keeping them as `F32` values.
    let reduced = samples.reduce_precision(8, 7)?;
    let host = reduced.copy_to_host()?;
    println!("reduce_precision(8, 7): {} = {host}", reduced.r#type());
    let round_trip = samples
        .convert_element_type(DataType::BF16)?
        .convert_element_type(DataType::F32)?;
    assert_eq!(host, round_trip.copy_to_host()?);

    // Narrow a tiny value to `F16`, which keeps it as a subnormal value,
    // and reduce it to the format of `F16`, which flushes it to zero.
    let tiny = place(Array::vector(vec![1e-5f32])?)?;
    let narrowed = tiny
        .convert_element_type(DataType::F16)?
        .convert_element_type(DataType::F32)?;
    let narrowed = narrowed.copy_to_host()?.elements::<f32>()?[0];
    let reduced = tiny.reduce_precision(5, 10)?;
    let reduced = reduced.copy_to_host()?.elements::<f32>()?[0];
    println!("1e-5: narrowed {narrowed:e}, reduced {reduced:e}");
    assert_eq!(narrowed, 168.0 * 2.0f32.powi(-24));
    assert_eq!(reduced, 0.0);

    // Quantize three blocks of four values to `F4E2M1FN` elements with one
    // `F8E4M3FN` scale per block, and narrow the same values directly. The
    // first block lies on the grid of `F4E2M1FN` values, the second block is
    // the first one divided by 128 and the third lies between grid values.
    let on_grid = [3.0f32, 1.5, 0.5, 6.0];
    let off_grid = [0.1f32, 0.2, 0.3, 0.4];
    let blocks = [on_grid, on_grid.map(|value| value / 128.0), off_grid];
    let values = place(Array::vector(blocks.concat())?)?;
    let narrowed = values
        .convert_element_type(DataType::F4E2M1FN)?
        .convert_element_type(DataType::F32)?;
    let quantized =
        values.block_quantize(4, DataType::F4E2M1FN, DataType::F8E4M3FN)?;
    let dequantized = quantized.block_dequantize([-1], DataType::F32)?;
    let scales = quantized.scales.convert_element_type(DataType::F32)?;
    println!("narrowed: {}", narrowed.copy_to_host()?);
    println!("scales: {}", scales.copy_to_host()?);
    println!("dequantized: {}", dequantized.copy_to_host()?);

    // Compare both with the original values. Block scaling recovers
    // the first eight values exactly and keeps the relative error of
    // the last four within the bound for a 1-bit mantissa.
    let error = max_relative_error(&narrowed, &values)?;
    let error = error.copy_to_host()?.elements::<f32>()?[0];
    println!("narrowed: error {error:.3e}");
    let error = max_relative_error(&dequantized, &values)?;
    let error = error.copy_to_host()?.elements::<f32>()?[0];
    println!("dequantized: error {error:.3e}");
    let dequantized = dequantized.copy_to_host()?.elements::<f32>()?;
    let values = values.copy_to_host()?.elements::<f32>()?;
    assert_eq!(dequantized[..8], values[..8]);
    assert!(error <= 0.25);

    // Compute an inner product of `BF16` vectors whose exact value, 257,
    // lies between two `BF16` values. Return it as `BF16` and as `F32`.
    let left = place(Array::vector(vec![256.0f32, 1.0])?)?
        .convert_element_type(DataType::BF16)?;
    let right = place(Array::vector(vec![1.0f32, 1.0])?)?
        .convert_element_type(DataType::BF16)?;
    let inner = DotDimensionNumbers::inner_product();
    let narrow = left.dot(&right, &inner)?;
    let wide =
        left.dot_with_accumulation_type(&right, &inner, DataType::F32)?;
    let (narrow_type, wide_type) = (narrow.r#type(), wide.r#type());
    let (narrow, wide) = (narrow.copy_to_host()?, wide.copy_to_host()?);
    println!("{narrow_type} = {narrow}, {wide_type} = {wide}");
    assert_eq!(wide.elements::<f32>()?, [257.0]);

    // Request the most accurate exponential that the backend provides.
    // The request does not change the data type of the result.
    let exponents = place(Array::vector(vec![0.0f32, 1.0])?)?;
    let exponentials = exponents.exp_with_accuracy(Accuracy::Highest)?;
    let exponentials = exponentials.copy_to_host()?.elements::<f32>()?;
    println!("exp: {exponentials:.4?}");
    assert_eq!(exponentials[0], 1.0);
    assert!((exponentials[1] - std::f32::consts::E).abs() < 1e-6);

    Ok(())
}
// ANCHOR_END: main
