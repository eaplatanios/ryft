// ANCHOR: imports
use ryft::kernels::KernelCall;
use ryft::xla::{ArrayTracer, trace_with_context};
use ryft::{
    Array, ArrayType, DataType, Operation, ProgramError, Reduce,
    differentiate_in_parent_at, kernel,
};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Trace the value and the gradient of `average_power`, and print the
    // operations of the program. It calls two kernels.
    let signal = ArrayType::new_static(DataType::F32, [5]);
    let program = trace_with_context(
        |_, samples: ArrayTracer| {
            let builder = differentiate_in_parent_at(samples);
            Ok(builder.value_and_gradient(|x| average_power(&x))?)
        },
        signal.clone(),
    )?;
    let program = program.into_flat_program();
    for instruction in program.entry_region_ref().instructions() {
        println!("{}", instruction.operation().name());
    }

    // Derive the second kernel from the definition, for input 0 and output
    // 0, and run it on the host. The mean gives every square a weight of 1/5.
    let samples = Array::vector(vec![-2.0f32, 1.0, 3.0, -4.0, 5.0])?;
    let weights = Array::vector(vec![0.2f32; 5])?;
    let definition = square_samples::definition(&signal)?;
    let pullback = definition.verify()?.pullback(&[0], &[0])?;
    let gradient = pullback.interpret(vec![samples, weights], 3)?.remove(0);
    assert_eq!(gradient.elements::<f32>()?, vec![-0.8, 0.4, 1.2, -1.6, 2.0]);
    println!("gradient = {gradient}");

    Ok(())
}
// ANCHOR_END: main
