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

    // Create a dispatcher for the second derivative. Its first `execute`
    // traces both gradient calls and requests compilation of the result.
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

    // Create a dispatcher for the original function. Its first `call`
    // traces the function and binds one call to that program in the
    // surrounding context, where differentiation can transform it.
    let primal = jit::<_, ArrayType, ArrayType, _>(
        |(), x| Ok(log_energy(x)?),
        &session,
        options,
    );
    let first = differentiate_in_parent_at(x)
        .gradient(|x| Ok::<_, ProgramError>(primal.call((), x)?))?;
    let first = first.copy_to_host()?.elements::<f32>()?[0];

    // Check both derivatives at x = 2.
    println!("first = {first:.4}, second = {second:.4}");
    assert!((first - 0.8).abs() < 1e-6);
    assert!((second + 0.24).abs() < 1e-6);

    // Compare the two dispatchers. Only `execute` requested compilation.
    let execution = curvature.statistics();
    let staging = primal.statistics();
    for (name, counts) in [("execute", execution), ("call", staging)] {
        let misses = counts.staged_cache_misses;
        let requests = counts.compilation_requests;
        println!("{name}: staged misses = {misses}, requests = {requests}");
    }
    assert_eq!(execution.staged_cache_misses, 0);
    assert_eq!(execution.compilation_requests, 1);
    assert_eq!(staging.staged_cache_misses, 1);
    assert_eq!(staging.compilation_requests, 0);

    Ok(())
}
// ANCHOR_END: main
