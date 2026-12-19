// ANCHOR: log_energy
/// Computes `ln(1 + x²)` for a scalar `x`.
fn log_energy<A: Mul + Ln1p>(x: A) -> Result<A, ProgramError> {
    x.mul(&x)?.ln_1p()
}
// ANCHOR_END: log_energy
