// ANCHOR: model
/// Features of four examples, one row per example, and their targets.
const FEATURES: [[f32; 3]; 4] =
    [[1.0, 2.0, 0.0], [0.0, 1.0, -1.0], [2.0, 0.0, 1.0], [1.0, 1.0, 1.0]];
const TARGETS: [f32; 4] = [1.0, -1.0, 2.0, 0.5];

/// Computes the squared error of a linear model on one example. The
/// prediction is the dot product of the weights and the features.
fn squared_error<A: Mul + Sub + Reduce>(
    weights: A,
    (features, target): (A, A),
) -> Result<A, ProgramError> {
    let prediction = weights.mul(&features)?.sum(&[0])?;
    let error = prediction.sub(&target)?;
    error.mul(&error)
}
// ANCHOR_END: model
