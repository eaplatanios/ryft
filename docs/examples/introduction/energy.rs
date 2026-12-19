// ANCHOR: energy
/// Computes the energy of one signal, the sum of its squared samples.
fn energy<A: Mul + Reduce>(samples: A) -> Result<A, ProgramError> {
    samples.mul(&samples)?.sum(&[0])
}
// ANCHOR_END: energy
