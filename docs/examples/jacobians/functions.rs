// ANCHOR: energies
/// Computes the energy of each row of `signals`, one signal per row.
fn energies<A: Mul + Reduce>(signals: A) -> Result<A, ProgramError> {
    signals.mul(&signals)?.sum(&[1])
}
// ANCHOR_END: energies

// ANCHOR: linear
/// A linear layer with separate weight and bias arrays.
#[derive(Clone, Parameterized)]
struct Linear<P: Parameter> {
    weights: P,
    bias: P,
}

/// Mean squared error of the predictions of a linear layer.
fn loss<A: ArrayOperations>(
    layer: Linear<A>,
    (inputs, targets): (A, A),
) -> Result<A, ProgramError> {
    let predictions = inputs
        .dot(&layer.weights, &DotDimensionNumbers::matmul())?
        + layer.bias;
    let errors = predictions - targets;
    (errors.clone() * errors).reduce(&[0, 1], ReductionKind::Mean)
}
// ANCHOR_END: linear
