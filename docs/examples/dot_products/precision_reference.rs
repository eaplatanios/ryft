// ANCHOR: imports
use ryft::{
    Array, Dot, DotAlgorithmPreset, DotDimensionNumbers, DotInputPrecision,
    DotPrecision, ProgramError,
};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), ProgramError> {
    // Create two vectors whose inner product is 3 + 2⁻¹⁰. `BF16` keeps 7
    // mantissa bits, so it rounds the first element, 1 + 2⁻¹⁰, to 1.
    let left = Array::vector(vec![1.0009765625f32, 2.0])?;
    let right = Array::vector(vec![1.0f32, 1.0])?;
    let inner = DotDimensionNumbers::inner_product();

    // Compute the inner product with four precisions. The first two only
    // ask for a precision per input, and the last two name an algorithm.
    let precisions: [DotPrecision; 4] = [
        DotPrecision::default(),
        DotInputPrecision::Highest.into(),
        DotAlgorithmPreset::BF16_BF16_F32.into(),
        DotAlgorithmPreset::TF32_TF32_F32.into(),
    ];
    let mut products = Vec::new();
    for precision in precisions {
        match left.dot_with_precision(&right, &inner, precision) {
            Ok(product) => {
                let product = product.elements::<f32>()?[0];
                println!("{precision}: {product}");
                products.push(Some(product));
            }
            Err(error) => {
                println!("{precision}: {error}");
                products.push(None);
            }
        }
    }

    // Only the `BF16` algorithm rounds the inputs on this backend.
    let exact = 3.0009765625f32;
    assert_eq!(products, [Some(exact), Some(exact), Some(3.0), Some(exact)]);

    Ok(())
}
// ANCHOR_END: main
