// ANCHOR: main
/// Squashes every sample into the range from -1 to 1 and then computes
/// the energy.
fn squashed_energy<A: Mul + Reduce + ryft::Tanh>(
    samples: A,
) -> Result<A, ProgramError> {
    energy(samples.tanh()?)
}

fn main() -> Result<(), ProgramError> {
    // Try to run the new function on a signal. This call requires
    // the signal backend to provide the `Tanh` capability.
    let context = SignalContext::default();
    let output = squashed_energy(context.signal(vec![-2.0, 0.0, 3.0]))?;
    println!("Signal: squashed energy = {output}");

    Ok(())
}
// ANCHOR_END: main
