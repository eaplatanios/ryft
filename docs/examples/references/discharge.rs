// ANCHOR: imports
use ryft::{
    Array, ArrayIrValue, ProgramError, ReferenceAddUpdate, ReferenceNew,
    ReferenceRead, ScanOptions, scan, trace,
};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), ProgramError> {
    // Trace the running sum into a program that takes the reference as an
    // input. Only the types of the inputs are recorded, so the reference
    // enters the program as an input of type `ref<f32[]>`.
    let total = ArrayIrValue::Array(Array::scalar(0.0f32)?).reference_new()?;
    let values = ArrayIrValue::Array(Array::vector(vec![1.0f32, 2.0, 3.0])?);
    let (_, program) = trace(
        |(total, values)| {
            let (_, sums) = scan(
                |_, total, value| {
                    total.add_update(&value)?;
                    let sum = total.read()?;
                    Ok((total, sum))
                },
                total,
                values,
                ScanOptions::new(),
            )?;
            Ok(sums)
        },
        (total, values.clone()),
    )?;
    println!("{program}");

    // Discharge the references, which rewrites the mutable state as
    // explicit values. Discharge works on a program with flat lists of
    // inputs and outputs, and this one has no captures.
    let discharged = program.into_flat_program().discharge_references(0)?;
    println!("{}", discharged.program());
    println!("public outputs: {}", discharged.output_count());
    for binding in discharged.external_reference_bindings() {
        println!("{binding:?}");
    }

    // Interpret the discharged program. The initial total is now an
    // ordinary array input and the final total an extra output.
    let initial = ArrayIrValue::Array(Array::scalar(10.0f32)?);
    let outputs = discharged.program().interpret(vec![initial, values])?;
    for output in &outputs {
        println!("{output}");
    }
    assert_eq!(outputs[1], ArrayIrValue::Array(Array::scalar(16.0f32)?));

    Ok(())
}
// ANCHOR_END: main
