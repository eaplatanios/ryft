// ANCHOR: distance
/// Computes `ln(1 + e)`, where `e` is the energy of the difference between
/// a signal and a reference signal.
fn distance<A: Sub + Mul + Reduce + Ln1p>(
    samples: A,
    reference: A,
) -> Result<A, ProgramError> {
    energy(samples.sub(&reference)?)?.ln_1p()
}
// ANCHOR_END: distance
