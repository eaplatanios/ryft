// ANCHOR: imports
use ryft::{
    Array, ArrayIrOperation, ArrayIrOperations, ArrayIrType, ArrayIrValue,
    ArrayOperation, ArrayType, DataType, Dimension, DimensionBounds,
    DimensionSize, DimensionVariable, EagerContext, Mul, ProgramError, Reduce,
    ReferenceAddUpdate, ReferenceFreeze, ReferenceNew, Shape, Trace,
};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Wrap the samples in an array IR value, which can hold an array, a
    // runtime dimension or a reference.
    let samples = Array::vector(vec![-2.0f32, 0.0, 3.0])?;
    let samples = ArrayIrValue::Array(samples);
    println!("energy = {}", energy(samples.clone())?);
    println!("mean power = {}", mean_power(samples)?);

    // Declare the type of a signal with any length from 1 to 8. The upper
    // bound is exclusive.
    let bounds = DimensionBounds::new(1, Some(9))?;
    let length = DimensionVariable::new("length", bounds);
    let length = Shape::new(vec![Dimension::Dynamic(length)]);
    let signal_type = ArrayType::new(DataType::F32, length);

    // Try to read the length while tracing over built-in arrays, whose
    // programs have no dimension values.
    type ArrayContext = EagerContext<Array, ArrayOperation<Array>>;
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
    type IrContext = EagerContext<ArrayIrValue<Array>, ArrayIrOperation<Array>>;
    let (_, program) =
        IrContext::trace(mean_power, ArrayIrType::Array(signal_type))?;
    println!("{program}");

    // Replay the program on signals of two different lengths.
    let signals = [vec![-2.0f32, 0.0, 3.0], vec![1.0f32, 2.0, 2.0, 4.0]];
    for samples in signals.clone() {
        let samples = ArrayIrValue::Array(Array::vector(samples)?);
        println!("replayed mean power = {}", program.interpret(samples)?);
    }

    // Keep a running total in a reference, which is a handle to mutable
    // storage, and add the energy of each signal to it.
    let zero = ArrayIrValue::Array(Array::scalar(0.0f32)?);
    let total = zero.reference_new()?;
    for samples in signals {
        let samples = ArrayIrValue::Array(Array::vector(samples)?);
        total.add_update(&energy(samples)?)?;
    }
    let total = total.freeze()?;
    println!("total energy = {total}");
    assert_eq!(total, ArrayIrValue::Array(Array::scalar(38.0f32)?));

    Ok(())
}
// ANCHOR_END: main
