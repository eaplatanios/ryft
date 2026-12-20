// ANCHOR: imports
use ryft::xla::{
    CompilationOptions, Error, ExportOptions, Session, StagedFunction,
};
use ryft::{ArrayOperations, ArrayType, DataType, ProgramError};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Error> {
    // Connect to XLA and choose a mesh of one device for the function.
    let session = Session::new()?;
    let options = CompilationOptions::new(session.mesh([])?);

    // Stage the function for a vector of three `F32` samples.
    let staged = StagedFunction::<ArrayType, ArrayType>::stage(
        |_, _, samples| Ok(checked_energy(samples)?),
        Vec::new(),
        ArrayType::new_static(DataType::F32, [3]),
        options,
    )?;

    // Print the StableHLO module that the session lowers the function to.
    let exported =
        session.export_staged_function(&staged, &ExportOptions::new())?;
    println!("{}", exported.to_stable_hlo()?);

    // Compile the function and read the program that XLA optimized.
    let compiled = session.compile_staged_function(staged)?;
    let optimized = compiled.executable().compiled_program().optimized()?;
    println!("optimized format = {:?}", optimized.format());
    let names = |text: &str| {
        optimized
            .bytes()
            .windows(text.len())
            .any(|bytes| bytes == text.as_bytes())
    };
    println!("optimized bytes contain ryft.print = {}", names("ryft.print"));
    println!("optimized bytes contain ryft.assert = {}", names("ryft.assert"));

    Ok(())
}
// ANCHOR_END: main
