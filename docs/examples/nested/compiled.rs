// ANCHOR: imports
use ryft::xla::{CompilationOptions, PlacementOptions, Session, jit};
use ryft::{
    Array, ArrayType, Ln1p, Mul, ProgramError, differentiate_at,
    differentiate_in_parent_at,
};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Create a session and compilation options for one device, and copy
    // the input to that device.
    let session = Session::new()?;
    let options = CompilationOptions::new(session.mesh([])?);
    let x =
        session.place(Array::scalar(2.0f32)?, PlacementOptions::default())?;

    // Compile the second derivative. Both gradients run while `jit` traces
    // the closure, so XLA compiles the derivative itself.
    let curvature = jit::<_, ArrayType, ArrayType, _>(
        |(), x| {
            let second = differentiate_at(x).gradient(|x| {
                differentiate_at(x)
                    .gradient(log_energy)
                    .map_err(ProgramError::from)
            })?;
            Ok(second)
        },
        &session,
        options.clone(),
    );
    let second = curvature.execute((), x.clone())?.copy_to_host()?;
    let second = second.elements::<f32>()?[0];

    // Compile the function itself and differentiate through a call of the
    // compiled function. The call records the compiled function as one
    // operation, which the parent context of `x` can differentiate.
    let compiled = jit::<_, ArrayType, ArrayType, _>(
        |(), x| Ok(log_energy(x)?),
        &session,
        options,
    );
    let first = differentiate_in_parent_at(x)
        .gradient(|x| Ok::<_, ProgramError>(compiled.call((), x)?))?;
    let first = first.copy_to_host()?.elements::<f32>()?[0];

    println!("first = {first:.4}, second = {second:.4}");
    assert!((first - 0.8).abs() < 1e-6);
    assert!((second + 0.24).abs() < 1e-6);

    Ok(())
}
// ANCHOR_END: main
