// ANCHOR: imports
use ryft::xla::{CompilationOptions, Error, PlacementOptions, Session, jit};
use ryft::{Array, ArrayType, Div, Mul, ProgramError, Reduce};
// ANCHOR_END: imports

// ANCHOR: loss
/// Averages squared errors over the valid rows of a single output column.
/// Use a binary mask with at least one valid row. Keep the padding finite
/// because multiplying a NaN or infinity by zero gives a NaN.
fn masked_loss<A: Mul + Div + Reduce>(
    errors: A,
    mask: A,
) -> Result<A, ProgramError> {
    // Zero the padding before squaring so large padding values cannot
    // overflow in the square.
    let valid = errors.mul(&mask)?;
    let total = valid.mul(&valid)?.sum(&[0, 1])?;
    total.div(&mask.sum(&[0, 1])?)
}
// ANCHOR_END: loss

// ANCHOR: main
fn main() -> Result<(), Error> {
    // Create a session and compile the loss on its first call for one
    // device. Both inputs are columns of eight numbers.
    let session = Session::new()?;
    let options = CompilationOptions::new(session.mesh([])?);
    let loss = jit::<_, (ArrayType, ArrayType), ArrayType, _>(
        |(), (errors, mask)| Ok(masked_loss(errors, mask)?),
        &session,
        options,
    );

    // Include a padding value whose square would overflow `F32`.
    let errors = vec![1.0f32, 2.0, 0.0, 3.0, 3.0, 3.0, 3.0, 1e20];
    let errors = Array::matrix(8, 1, errors)?;
    let errors = session.place(errors, PlacementOptions::default())?;
    for (count, expected) in [(3, 5.0f32 / 3.0), (4, 14.0 / 4.0)] {
        // Mark the valid rows without changing either input shape.
        let mut mask = vec![0.0f32; 8];
        mask[..count].fill(1.0);
        let mask = Array::matrix(8, 1, mask)?;
        let mask = session.place(mask, PlacementOptions::default())?;

        // Read the scalar on the host and check its value.
        let value = loss.execute((), (errors.clone(), mask))?;
        let value = value.copy_to_host()?.elements::<f32>()?[0];
        println!("{count} rows: {value:.4}");
        assert!((value - expected).abs() < 1e-6);
    }

    // Check that the second mask reused the first specialization.
    assert_eq!(loss.statistics().dispatch_misses, 1);
    assert_eq!(loss.statistics().dispatch_hits, 1);

    Ok(())
}
// ANCHOR_END: main
