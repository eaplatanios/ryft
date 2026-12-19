// ANCHOR: imports
use ryft::kernels::KernelCall;
use ryft::xla::{
    ArrayTracer, CompilationOptions, PlacementOptions, Session, jit,
    trace_with_context,
};
use ryft::{Array, ArrayType, DataType, ProgramError, Reduce, kernel};
// ANCHOR_END: imports

// ANCHOR: average_power
/// Computes the average power of a signal, the mean of its squared samples.
fn average_power<A: KernelCall + Reduce>(
    samples: &A,
) -> Result<A, ProgramError> {
    square_samples(samples)?.mean(&[0])
}
// ANCHOR_END: average_power

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Compute the expected result on the host, where the kernel call runs
    // the interpreter.
    let samples = Array::vector(vec![-2.0f32, 1.0, 3.0, -4.0, 5.0])?;
    let expected = average_power(&samples)?;
    assert_eq!(expected.elements::<f32>()?, vec![11.0]);
    println!("host = {:?}", expected.elements::<f32>()?);

    // Trace the same function for XLA. Tracing needs only the type of the
    // input, a vector of five `F32` values.
    let signal = ArrayType::new_static(DataType::F32, [5]);
    let program = trace_with_context(
        |_, samples: ArrayTracer| average_power(&samples),
        signal,
    )?;
    println!("{program}");

    // Compile and run the function with XLA on the CPU, without naming a
    // kernel compiler. The session connects this program to XLA's devices.
    let session = Session::new()?;
    let options = CompilationOptions::new(session.mesh([])?);
    let compiled = jit::<_, ArrayType, ArrayType, _>(
        |(), samples| Ok(average_power(&samples)?),
        &session,
        options,
    );
    let input = session.place(samples, PlacementOptions::default())?;
    match compiled.execute((), input) {
        Ok(_) => return Err("expected a missing compiler binding".into()),
        Err(error) => println!("{error}"),
    }

    Ok(())
}
// ANCHOR_END: main
