//! Traces a batched function and prints the program that the batching rule produces.
//!
//! This is the example of the `ryft-core` README with the lines of its "Tracing a Batched Function" section inserted
//! before the final assertion. Run it with `cargo run -p ryft --no-default-features --example core_batched_tracing`.

use ryft::{Array, BatchAxis, Mul, ProgramError, Reduce, batch, differentiate_at, trace};

/// For a signal x, the energy is E(x) = ∑ᵢ xᵢ² = ‖x‖₂².
fn energy<A: Mul + Reduce>(samples: A) -> Result<A, ProgramError> {
    samples.mul(&samples)?.sum(&[0])
}

fn main() -> Result<(), ProgramError> {
    let samples = Array::vector(vec![-2.0f32, 0.0, 3.0])?;

    // Record the map x ↦ E(x) for any vector of three `F32` samples.
    let (_, program) = trace(energy, samples.clone())?;

    // E(x) = (−2)² + 0² + 3² = 13.
    // Each sample contributes ∂E/∂xᵢ = 2xᵢ, so ∇E(x) = 2x = [−4, 0, 6].
    let (value, gradient) = differentiate_at(samples).value_and_gradient(energy)?;
    assert_eq!(value.elements::<f32>()?, vec![13.0]);
    assert_eq!(gradient.elements::<f32>()?, vec![-4.0, 0.0, 6.0]);

    // Replay the program on a second signal y, where E(y) = 1² + 2² + 2² = 9.
    let next = Array::vector(vec![1.0f32, 2.0, 2.0])?;
    assert_eq!(program.interpret(next.clone())?, energy(next)?);

    let signals = Array::matrix(2, 3, vec![-2.0f32, 0.0, 3.0, 1.0, 2.0, 2.0])?;

    // Batching over rows gives one energy per signal, [E(x), E(y)] = [13, 9].
    let energies = batch(energy, signals.clone(), BatchAxis::new(0), BatchAxis::new(0), None)?;
    assert_eq!(energies.elements::<f32>()?, vec![13.0, 9.0]);

    let (_, batched) = trace(|x| Ok(batch(energy, x, BatchAxis::new(0), BatchAxis::new(0), None)?), signals.clone())?;
    println!("{batched}");
    assert_eq!(batched.interpret(signals.clone())?, energies);

    // A direct call sums down each column i, giving xᵢ² + yᵢ² at each sample position.
    assert_eq!(energy(signals)?.elements::<f32>()?, vec![5.0, 4.0, 13.0]);

    Ok(())
}
