// ANCHOR: imports
use ryft::xla::{Error, PlacementOptions, Platform, Session};
use ryft::{
    Array, Dot, DotAlgorithmPreset, DotDimensionNumbers, DotInputPrecision,
    DotPrecision,
};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Error> {
    // Create a session on the CPU. The results below depend on the
    // platform, and this program checks those of the CPU.
    let session = Session::builder().platform(Platform::Cpu).build()?;

    // Create two vectors whose inner product is 3 + 2⁻¹⁰ and copy them to a
    // device. `BF16` keeps 7 mantissa bits, so it rounds the first element,
    // 1 + 2⁻¹⁰, to 1.
    let left = Array::vector(vec![1.0009765625f32, 2.0])?;
    let right = Array::vector(vec![1.0f32, 1.0])?;
    let (left, right) =
        session.place((left, right), PlacementOptions::default())?;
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
                let product = product.copy_to_host()?.elements::<f32>()?[0];
                println!("{precision}: {product}");
                products.push(Some(product));
            }
            Err(error) => {
                println!("{precision}: {error}");
                products.push(None);
            }
        }
    }

    // XLA on the CPU rounds the inputs for the `BF16` algorithm,
    // like the reference backend, and rejects the `TF32` algorithm.
    let exact = 3.0009765625f32;
    assert_eq!(products, [Some(exact), Some(exact), Some(3.0), None]);

    Ok(())
}
// ANCHOR_END: main
