// ANCHOR: imports
use ryft::xla::{CompilationOptions, PlacementOptions, Session, jit};
use ryft::{Array, ArrayType, Ln1p, Mul, ProgramError, differentiate_at};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Set up the same session, input and dispatcher for the primal.
    let session = Session::new()?;
    let options = CompilationOptions::new(session.mesh([])?);
    let x =
        session.place(Array::scalar(2.0f32)?, PlacementOptions::default())?;
    let primal = jit::<_, ArrayType, ArrayType, _>(
        |(), x| Ok(log_energy(x)?),
        &session,
        options,
    );

    // Try to differentiate the staged call with array tracers alone.
    let first = differentiate_at(x)
        .gradient(|x| Ok::<_, ProgramError>(primal.call((), x)?))?;
    println!("first = {:.4}", first.copy_to_host()?.elements::<f32>()?[0]);

    Ok(())
}
// ANCHOR_END: main
