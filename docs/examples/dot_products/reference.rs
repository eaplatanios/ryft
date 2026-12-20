// ANCHOR: imports
use ryft::{
    Array, ArrayType, DataType, Dot, DotDimensionNumbers, Einsum, Typed,
};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), ProgramError> {
    // Create a matrix with shape [2, 3] and a matrix with shape [3, 2].
    let a = Array::matrix(2, 3, vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0])?;
    let b = Array::matrix(3, 2, vec![1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0])?;

    // Multiply them. `matmul` contracts dimension 1 of `a` with dimension 0
    // of `b`, and the einsum names the same contraction with labels.
    let product = a.dot(&b, &DotDimensionNumbers::matmul())?;
    println!("a · b: {} = {product}", product.r#type());
    let explicit = DotDimensionNumbers::new(vec![1], vec![0], vec![], vec![]);
    assert_eq!(a.dot(&b, &explicit)?, product);
    assert_eq!(a.einsum_with("ij,jk->ik", [&b])?, product);

    // Contract dimension 1 of `a` with dimension 1 of `a`, which multiplies
    // `a` by its transpose without transposing it first.
    let rows = DotDimensionNumbers::new(vec![1], vec![1], vec![], vec![]);
    let gram = a.dot(&a, &rows)?;
    println!("a · aᵀ: {} = {gram}", gram.r#type());
    assert_eq!(a.einsum_with("ij,kj->ik", [&a])?, gram);

    // Multiply two matrices by two vectors, one pair per batch item.
    // Dimension 0 of both inputs is a batching dimension, so it pairs the
    // items, and dimension 2 of `x` contracts with dimension 1 of `y`.
    let values = (1..=12).map(|value| value as f32).collect::<Vec<_>>();
    let x = Array::from_elements(
        ArrayType::new_static(DataType::F32, [2, 2, 3]),
        &values,
    )?;
    let y = Array::matrix(2, 3, vec![1.0f32, 0.0, 1.0, 0.0, 1.0, 0.0])?;
    let batched = DotDimensionNumbers::new(vec![2], vec![1], vec![0], vec![0]);
    let products = x.dot(&y, &batched)?;
    println!("x · y: {} = {products}", products.r#type());
    assert_eq!(x.einsum_with("bij,bj->bi", [&y])?, products);

    // Attend with three queries over two keys. The first query is zero, so
    // it scores both keys equally. The other two queries score one key with
    // ln(3) and the other with zero.
    let ln_3 = 3.0f32.ln();
    let queries = Array::matrix(
        3,
        4,
        vec![0.0, 0.0, 0.0, 0.0, ln_3, 0.0, 0.0, 0.0, 0.0, ln_3, 0.0, 0.0],
    )?;
    let keys =
        Array::matrix(2, 4, vec![2.0f32, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0])?;
    let values = Array::matrix(2, 2, vec![4.0f32, 0.0, 0.0, 4.0])?;
    let scale = Array::scalar(0.5f32)?;
    let (weights, outputs) = attention(&queries, &keys, &values, &scale)?;

    // Compare the results with the values computed by hand.
    let weights = weights.elements::<f32>()?;
    let outputs = outputs.elements::<f32>()?;
    println!("weights = {:.4?}", weights.chunks(2).collect::<Vec<_>>());
    println!("outputs = {:.4?}", outputs.chunks(2).collect::<Vec<_>>());
    let expected_weights = [0.5f32, 0.5, 0.75, 0.25, 0.25, 0.75];
    let expected_outputs = [2.0f32, 2.0, 3.0, 1.0, 1.0, 3.0];
    assert_eq!(weights.len(), expected_weights.len());
    assert_eq!(outputs.len(), expected_outputs.len());
    for (weight, expected) in weights.iter().zip(expected_weights) {
        assert!((weight - expected).abs() < 1e-6);
    }
    for (output, expected) in outputs.iter().zip(expected_outputs) {
        assert!((output - expected).abs() < 1e-5);
    }

    Ok(())
}
// ANCHOR_END: main
