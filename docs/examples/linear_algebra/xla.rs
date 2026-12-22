// ANCHOR: imports
use ryft::xla::{Error, PlacementOptions, Session};
use ryft::{
    Array, ArrayType, Cholesky, DataType, MatrixNorm, MatrixNormKind,
    SingularValueDecomposition, Sub, differentiate_at,
};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Error> {
    // Create a session, which connects this program to the devices that
    // XLA can run on, and a function that copies a host array to a device.
    let session = Session::new()?;
    let place =
        |array: Array| session.place(array, PlacementOptions::default());

    // Fit the line `y = x0 + x1 t` to the points (0, 1), (1, 1) and (2, 4).
    // Each row of `a` holds the factors of `x0` and `x1` for one point.
    let a = place(Array::matrix(3, 2, vec![1.0f32, 0.0, 1.0, 1.0, 1.0, 2.0])?)?;
    let b = place(Array::matrix(3, 1, vec![1.0f32, 1.0, 4.0])?)?;
    let x = least_squares(&a, &b)?.copy_to_host()?;
    println!("x = {:.4?}", x.elements::<f32>()?);
    assert_close(&x, &[0.5, 1.5])?;

    // Approximate a matrix of rank 2 by one of rank 1. The largest
    // difference that remains is the second singular value.
    let matrix = place(Array::matrix(2, 2, vec![3.0f32, 0.0, 4.0, 5.0])?)?;
    let singular_values = matrix.singular_values()?.copy_to_host()?;
    println!("singular values = {:.4?}", singular_values.elements::<f32>()?);
    assert_close(&singular_values, &[6.7082, 2.2361])?;
    let approximation = rank_one(&matrix)?;
    let error = approximation.sub(&matrix)?;
    let error = error.matrix_norm(MatrixNormKind::Spectral)?.copy_to_host()?;
    let approximation = approximation.copy_to_host()?;
    println!("rank 1 = {:.4?}", approximation.elements::<f32>()?);
    println!("error = {:.4?}", error.elements::<f32>()?);
    assert_close(&approximation, &[1.5, 1.5, 4.5, 4.5])?;
    assert_close(&error, &[2.2361])?;

    // Compute every norm of the same matrix.
    for (kind, expected) in [
        (MatrixNormKind::Frobenius, 7.0711),
        (MatrixNormKind::One, 7.0),
        (MatrixNormKind::Infinity, 9.0),
        (MatrixNormKind::Spectral, 6.7082),
        (MatrixNormKind::Nuclear, 8.9443),
    ] {
        let norm = matrix.matrix_norm(kind)?.copy_to_host()?;
        println!("{kind:?} norm = {:.4?}", norm.elements::<f32>()?);
        assert_close(&norm, &[expected])?;
    }

    // Differentiate the spectral norm with respect to the matrix.
    let gradient = differentiate_at(matrix)
        .gradient(|matrix| matrix.matrix_norm(MatrixNormKind::Spectral))?
        .copy_to_host()?;
    println!("gradient = {:.4?}", gradient.elements::<f32>()?);
    assert_close(&gradient, &[0.2236, 0.2236, 0.6708, 0.6708])?;

    // Factor a batch of two symmetric matrices. The second one is not
    // positive definite, which leaves the first factor intact.
    let batch = place(Array::from_elements(
        ArrayType::new_static(DataType::F32, [2, 2, 2]),
        &[4.0f32, 2.0, 2.0, 5.0, 1.0, 2.0, 2.0, 1.0],
    )?)?;
    let factors = batch.cholesky()?.copy_to_host()?.elements::<f32>()?;
    println!("factors = {:.4?}", factors.chunks(4).collect::<Vec<_>>());
    assert_eq!(factors[..4], [2.0, 0.0, 1.0, 2.0]);
    assert!(factors[4].is_nan());

    Ok(())
}

/// Checks that the elements of `actual` round to those of `expected`.
fn assert_close(actual: &Array, expected: &[f32]) -> Result<(), Error> {
    let actual = actual.elements::<f32>()?;
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert!((actual - expected).abs() < 1e-4);
    }
    Ok(())
}
// ANCHOR_END: main
