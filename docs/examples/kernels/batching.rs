// ANCHOR: imports
use ryft::kernels::KernelCall;
use ryft::xla::{ArrayTracer, trace_with_context};
use ryft::{
    Array, ArrayType, BatchAxis, BatchAxisSpecification, DataType,
    ProgramError, Reduce, Slice, batch_in_parent, kernel,
};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Trace the function for a batch of two signals. Batching in the parent
    // context batches the kernel call itself.
    let signals = ArrayType::new_static(DataType::F32, [2, 5]);
    let program = trace_with_context(
        |_, signals: ArrayTracer| {
            Ok(batch_in_parent(
                |signal| average_power(&signal),
                signals,
                BatchAxis::new(0),
                BatchAxis::new(0),
                BatchAxisSpecification::default(),
            )?)
        },
        signals,
    )?;
    println!("{program}");

    // Batch the verified definition the same way and interpret it on the
    // host. Both arrays of the kernel gain a batch axis at position 0.
    let signal = ArrayType::new_static(DataType::F32, [5]);
    let definition = square_samples::definition(&signal)?;
    let batched = definition.batched(2, &[Some(0), Some(0)], 6)?;
    let samples = Array::matrix(
        2,
        5,
        vec![-2.0f32, 1.0, 3.0, -4.0, 5.0, 1.0, 2.0, 2.0, 0.0, 4.0],
    )?;
    let squares = batched.interpret(vec![samples.clone()], 6)?.remove(0);
    println!("{squares}");

    // Check every batch item against an ordinary call.
    for item in 0..2 {
        let expected = square_samples(&samples.index_axis(0, item, false)?)?;
        assert_eq!(squares.index_axis(0, item, false)?, expected);
    }

    Ok(())
}
// ANCHOR_END: main
