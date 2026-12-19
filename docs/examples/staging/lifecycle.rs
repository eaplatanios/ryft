// ANCHOR: imports
use ryft::xla::{
    CompilationOptions, Error, PlacementOptions, Session, StagedFunction, jit,
};
use ryft::{Array, ArrayType, DataType, Mul, ProgramError, Reduce};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Error> {
    // Create a session and compile for one of its devices. The closure
    // reads how often XLA compiled a program for this session so far.
    let session = Session::new()?;
    let options = CompilationOptions::new(session.mesh([])?);
    let compilations = || session.compilation_cache().statistics().compilations;

    // Stage the function for three `F32` samples. Staging traces the
    // function into a program and compiles nothing.
    let samples = ArrayType::new_static(DataType::F32, [3]);
    let staged = StagedFunction::<ArrayType, ArrayType>::stage(
        |_, _, samples| Ok(energy(samples)?),
        Vec::new(),
        samples,
        options.clone(),
    )?;
    println!("staged program:\n{}", staged.source_program().program());
    println!("XLA compilations after staging = {}", compilations());

    // Lower and compile the staged function before any input exists.
    let compiled = session.compile_staged_function(staged)?;
    println!("XLA compilations after compiling = {}", compilations());
    println!(
        "compiled for {} -> {}",
        compiled.input_types()[0],
        compiled.output_types()[0]
    );

    // Execute the compiled function and wait for the whole call to finish.
    let input = Array::vector(vec![-2.0f32, 0.0, 3.0])?;
    let input = session.place(input, PlacementOptions::default())?;
    let execution = compiled.executable().execute_async(&session, input);
    let output = execution.r#await()?;
    println!("energy = {:?}", output.copy_to_host()?.elements::<f32>()?);

    // Try four samples. The compiled function accepts only the input type
    // that it was compiled for.
    let input = Array::vector(vec![1.0f32, 2.0, 2.0, 0.0])?;
    let input = session.place(input, PlacementOptions::default())?;
    match compiled.executable().execute(&session, input) {
        Ok(_) => panic!("four samples should not match `f32[3]`"),
        Err(error) => println!("four samples: {error}"),
    }

    // Wrap the same function in a dispatcher. Its first call traces,
    // lowers and requests a compilation for the shape of its input.
    let dispatcher = jit::<_, ArrayType, ArrayType, _>(
        |(), samples| Ok(energy(samples)?),
        &session,
        options,
    );
    let input = Array::vector(vec![1.0f32, 2.0, 2.0])?;
    let input = session.place(input, PlacementOptions::default())?;
    let output = dispatcher.execute((), input)?;
    println!("energy = {:?}", output.copy_to_host()?.elements::<f32>()?);
    let statistics = dispatcher.statistics();
    println!(
        "dispatch misses = {}, compilation requests = {}",
        statistics.dispatch_misses, statistics.compilation_requests
    );
    println!("XLA compilations after the jit call = {}", compilations());

    // The session found the executable compiled ahead of time in its
    // cache, so XLA did not compile again.
    assert_eq!(compilations(), 1);

    Ok(())
}
// ANCHOR_END: main
