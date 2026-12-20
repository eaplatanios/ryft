// ANCHOR: main
fn main() -> Result<(), ProgramError> {
    // Trace `energy` with a signal. Tracing records each operation
    // in a program instead of binding it in the signal's context.
    let context = SignalContext::default();
    let samples = context.signal(vec![-2.0, 0.0, 3.0]);
    let (_, program) = ryft::trace(energy, samples)?;
    println!("{program}");
    println!("bound operations: {}", context.bound_operations());
    assert_eq!(context.bound_operations(), 0);

    // Interpret the program on another signal. Every operation
    // of the program is bound in the context.
    let next = context.signal(vec![1.0, 2.0, 2.0]);
    let output = program.interpret_in_context(&context, next)?;
    println!("Signal: energy = {output}");
    println!("bound operations: {}", context.bound_operations());
    assert_eq!(context.bound_operations(), 2);

    // Compare with an eager call on the reference backend.
    let expected = energy(Array::vector(vec![1.0f32, 2.0, 2.0])?)?;
    assert_eq!(output.samples, expected.elements::<f32>()?);

    Ok(())
}
// ANCHOR_END: main
