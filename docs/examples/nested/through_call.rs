// ANCHOR: imports
use ryft::xla::{CompilationOptions, PlacementOptions, Session, jit};
use ryft::{Array, ArrayType, Ln1p, Mul, ProgramError, differentiate_at};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let session = Session::new()?;
    let options = CompilationOptions::new(session.mesh([])?);
    let x =
        session.place(Array::scalar(2.0f32)?, PlacementOptions::default())?;
    let compiled = jit::<_, ArrayType, ArrayType, _>(
        |(), x| Ok(log_energy(x)?),
        &session,
        options,
    );

    // Differentiate through a call of the compiled function, starting from
    // `differentiate_at`.
    let first = differentiate_at(x)
        .gradient(|x| Ok::<_, ProgramError>(compiled.call((), x)?))?;
    println!("first = {:.4}", first.copy_to_host()?.elements::<f32>()?[0]);

    Ok(())
}
// ANCHOR_END: main
