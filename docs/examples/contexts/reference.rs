// ANCHOR: imports
use ryft::{
    Array, ArrayOperation, ArrayType, DataType, EagerContext, Mul,
    ProgramError, Reduce, Zero, differentiate_at, trace,
};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Use one signal for the eager call, replay and gradient.
    let samples = Array::vector(vec![-2.0f32, 0.0, 3.0])?;

    // Call the function eagerly. Each operation computes its result as soon
    // as the function reaches it.
    let value = energy(samples.clone())?;
    println!("eager energy = {:?}", value.elements::<f32>()?);

    // Trace the function. Ryft calls it once with a tracer that stands in for
    // a vector of three samples and records each operation in a program.
    let (_, program) = trace(energy, samples.clone())?;
    println!("{program}");

    // Replay the recorded program on the samples.
    let replayed = program.interpret(samples.clone())?;
    println!("replayed energy = {:?}", replayed.elements::<f32>()?);

    // Differentiate the function in the context that Ryft recovers from the
    // samples.
    let gradient = differentiate_at(samples.clone()).gradient(energy)?;
    println!("gradient = {:?}", gradient.elements::<f32>()?);

    // Name the same context explicitly. An eager context holds no state, so
    // this one is interchangeable with the one recovered from the samples.
    let context = EagerContext::<Array, ArrayOperation<Array>>::new();
    let explicit =
        differentiate_at(samples).in_context(&context).gradient(energy)?;
    assert_eq!(explicit, gradient);

    // Create an array without any input array. Only the context knows where
    // the new array belongs.
    let zeros = context.zero(&ArrayType::new_static(DataType::F32, [3]))?;
    println!("zeros = {:?}", zeros.elements::<f32>()?);

    Ok(())
}
// ANCHOR_END: main
