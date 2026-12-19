// ANCHOR: imports
use ryft::xla::{PlacementOptions, Session};
use ryft::{
    Array, ArrayType, DataType, Mul, ProgramError, ProjectedContext, Reduce,
    Zero, differentiate_at, trace,
};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Create a session, which connects this program to the devices that XLA
    // can run on, and copy the samples to a device.
    let session = Session::new()?;
    let samples = Array::vector(vec![-2.0f32, 0.0, 3.0])?;
    let samples = session.place(samples, PlacementOptions::default())?;

    // Call the function eagerly. Each operation is compiled and runs on the
    // device as soon as the function reaches it.
    let value = energy(samples.clone())?;
    println!("eager energy = {:?}", value.copy_to_host()?.elements::<f32>()?);

    // Trace the function. Ryft calls it once with a tracer that stands in for
    // a vector of three samples and records each operation in a program.
    let (_, program) = trace(energy, samples.clone())?;
    println!("{program}");

    // Name the context in which to replay the program. The session works
    // with array IR values, and the projection presents it as a context over
    // arrays.
    let context = ProjectedContext::new(session.clone());
    let replayed = program.interpret_in_context(&context, samples.clone())?;
    let replayed = replayed.copy_to_host()?.elements::<f32>()?;
    println!("replayed energy = {replayed:?}");

    // Differentiate the function in the context that Ryft recovers
    // from the samples.
    let gradient = differentiate_at(samples.clone()).gradient(energy)?;
    let gradient = gradient.copy_to_host()?.elements::<f32>()?;
    println!("gradient = {gradient:?}");

    // Name the same context explicitly.
    let explicit =
        differentiate_at(samples).in_context(&context).gradient(energy)?;
    assert_eq!(explicit.copy_to_host()?.elements::<f32>()?, gradient);

    // Create an array without any input array. Only the context knows where
    // the new array belongs.
    let zeros = context.zero(&ArrayType::new_static(DataType::F32, [3]))?;
    println!("zeros = {:?}", zeros.copy_to_host()?.elements::<f32>()?);

    Ok(())
}
// ANCHOR_END: main
