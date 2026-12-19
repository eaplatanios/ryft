// ANCHOR: imports
use ryft::xla::{Error, PlacementOptions, Session, Type, Value};
use ryft::{
    Array, ArrayIrOperations, ArrayType, DataType, Dimension, DimensionBounds,
    DimensionSize, DimensionVariable, Mul, ProgramError, ProjectedContext,
    Reduce, ReferenceAddUpdate, ReferenceFreeze, ReferenceNew, Shape, Trace,
};
// ANCHOR_END: imports

// ANCHOR: main
/// Copies an array value to the host (i.e., to a Rust data structure).
fn host(value: &Value) -> Result<Array, Error> {
    let array = value.as_array().expect("the value is an array");
    Ok(array.copy_to_host()?)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Create a session, which connects this program to the devices that XLA
    // can run on, and a function that places samples on a device. `Value`
    // is the array IR value of XLA, which can hold an array, a runtime
    // dimension or a reference.
    let session = Session::new()?;
    let place = |samples: Vec<f32>| -> Result<Value, Error> {
        let samples = Array::vector(samples)?;
        let options = PlacementOptions::default();
        Ok(Value::Array(session.place(samples, options)?))
    };

    let samples = place(vec![-2.0f32, 0.0, 3.0])?;
    println!("energy = {}", host(&energy(samples.clone())?)?);
    println!("mean power = {}", host(&mean_power(samples)?)?);

    // Declare the type of a signal with any length from 1 to 8. The upper
    // bound is exclusive.
    let bounds = DimensionBounds::new(1, Some(9))?;
    let length = DimensionVariable::new("length", bounds);
    let length = Shape::new(vec![Dimension::Dynamic(length)]);
    let signal_type = ArrayType::new(DataType::F32, length);

    // Try to read the length while tracing over XLA arrays, whose programs
    // have no dimension values.
    type ArrayContext = ProjectedContext<Session, ArrayType>;
    let traced = ArrayContext::trace(
        |samples| {
            samples.dimension_size(0)?;
            Ok(samples)
        },
        signal_type.clone(),
    );
    let error = traced.unwrap_err().to_string();
    assert!(error.ends_with("use array IR values for dynamic extents"));
    println!("arrays: the length has no value");

    // Trace the mean power over array IR values instead.
    let (_, program) = Session::trace(mean_power, Type::Array(signal_type))?;
    println!("{program}");

    // Replay the program in the session on signals of two different
    // lengths.
    let signals = [vec![-2.0f32, 0.0, 3.0], vec![1.0f32, 2.0, 2.0, 4.0]];
    for samples in signals.clone() {
        let power = program.interpret_in_context(&session, place(samples)?)?;
        println!("replayed mean power = {}", host(&power)?);
    }

    // Keep a running total in a reference, which is a handle to mutable
    // storage, and add the energy of each signal to it.
    let zero = Array::scalar(0.0f32)?;
    let zero = session.place(zero, PlacementOptions::default())?;
    let total = Value::Array(zero).reference_new()?;
    for samples in signals {
        total.add_update(&energy(place(samples)?)?)?;
    }
    let total = host(&total.freeze()?)?;
    println!("total energy = {total}");
    assert_eq!(total, Array::scalar(38.0f32)?);

    Ok(())
}
// ANCHOR_END: main
