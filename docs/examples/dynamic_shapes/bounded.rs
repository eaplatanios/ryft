// ANCHOR: imports
use ryft::xla::{
    CompilationOptions, CompiledFunction, Error, PlacementOptions, Session,
};
use ryft::{
    Array, ArrayType, DataType, Dimension, DimensionBounds, DimensionVariable,
    Mul, ProgramError, Reduce, Shape,
};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Error> {
    // Create a session, which connects this program to the devices that
    // XLA can run on, and compile for one of its devices.
    let session = Session::new()?;
    let options = CompilationOptions::new(session.mesh([])?);

    // Declare a dimension variable for the length of a signal. Its bounds
    // admit every extent from 1 to 8, and the upper bound is exclusive.
    let bounds = DimensionBounds::new(1, Some(9))?;
    let length = DimensionVariable::new("length", bounds);
    let signal_type = ArrayType::new(
        DataType::F32,
        Shape::new(vec![Dimension::Dynamic(length)]),
    );
    println!("input type = {signal_type}");

    // Compile one version of `energy` for all eight lengths.
    let compiled = CompiledFunction::<ArrayType, ArrayType>::compile(
        |_, _, samples| Ok(energy(samples)?),
        Vec::new(),
        signal_type,
        &session,
        options,
    )?;
    let executable = compiled.executable();

    // Run the executable on signals of four different lengths.
    for length in [3, 5, 8, 9] {
        let samples = vec![2.0f32; length];
        let input = Array::vector(samples)?;
        let input = session.place(input, PlacementOptions::default())?;
        match executable.execute(&session, input) {
            Ok(output) => {
                let output = output.copy_to_host()?.elements::<f32>()?;
                println!("length {length}: energy = {output:?}");
                assert_eq!(output, vec![4.0 * length as f32]);
            }
            Err(error) => println!("length {length}: {error}"),
        }
    }
    println!("compiled programs = {}", session.cached_program_count());

    Ok(())
}
// ANCHOR_END: main
