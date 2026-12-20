// ANCHOR: imports
use ryft::xla::{CompilationOptions, Error, PlacementOptions, Session, jit};
use ryft::{
    Abs, Add, Array, ArrayOperations, ArrayType, BatchAxis, Compare, Div,
    FillLike, Mul, NestedTracingContext, OneLike, ProgramError, Scan,
    ScanOptions, Sub, Tracer, Value, While, WhileOptions, batch,
    differentiate_at, scan, r#while,
};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Error> {
    // Create a session, which connects this program to the devices that
    // XLA can run on, and a function that copies a host array to a device.
    let session = Session::new()?;
    let place =
        |array: Array| session.place(array, PlacementOptions::default());

    // Limit the loop to 20 steps and check the squared estimate. Reaching
    // the limit returns the last estimate even if it has not converged.
    let bounded = WhileOptions::new().with_iteration_bound(20)?;
    let two = place(Array::scalar(2.0f32)?)?;
    let root = newton_sqrt(two.clone(), bounded.clone())?;
    let root = root.copy_to_host()?;
    let estimate = root.elements::<f32>()?[0];
    assert!((estimate * estimate - 2.0).abs() <= 2.0 * TOLERANCE);
    println!("newton_sqrt(2) = {root}");

    // Differentiate through the loop. The derivative of the square root
    // at 2 is 1 / (2 sqrt(2)), which is about 0.35355.
    let gradient = differentiate_at(two.clone())
        .gradient(|a| newton_sqrt(a, bounded.clone()))?;
    let gradient = gradient.copy_to_host()?;
    println!("gradient = {gradient}");
    assert!((gradient.elements::<f32>()?[0] - 0.35355).abs() < 1e-4);

    // Map the loop over axis 0. Each item keeps its estimate as soon as
    // it converges. Check every item, including the last to converge.
    let samples = [1.0f32, 2.0, 73.0];
    let inputs = place(Array::vector(samples.to_vec())?)?;
    let roots = batch(
        |a| newton_sqrt(a, bounded.clone()),
        inputs,
        BatchAxis::new(0),
        BatchAxis::new(0),
        None,
    )?;
    let roots = roots.copy_to_host()?.elements::<f32>()?;
    println!("batched roots = {roots:.5?}");
    assert_eq!(roots.len(), samples.len());
    for (a, y) in samples.into_iter().zip(roots) {
        assert!((y * y - a).abs() <= a * TOLERANCE);
    }

    // Remove the bound only for tracing. On its first call the `jit`
    // dispatcher traces the gradient for one device. Reverse mode cannot
    // stage this backward pass, so the call fails before execution.
    let options = CompilationOptions::new(session.mesh([])?);
    let unbounded = jit::<_, ArrayType, ArrayType, _>(
        |(), a| {
            let gradient = differentiate_at(a)
                .gradient(|a| newton_sqrt(a, WhileOptions::new()))?;
            Ok(gradient)
        },
        &session,
        options.clone(),
    );
    match unbounded.execute((), two.clone()) {
        Err(error) => {
            let message = error.to_string();
            println!("{}", message.split(" (").next().unwrap_or_default());
        }
        Ok(_) => panic!("a staged unbounded loop should not transpose"),
    }

    // Restore the bound so the traced program can reserve enough space
    // for the backward pass. Check the derivative against the exact one.
    let compiled = jit::<_, ArrayType, ArrayType, _>(
        |(), a| {
            let gradient = differentiate_at(a)
                .gradient(|a| newton_sqrt(a, bounded.clone()))?;
            Ok(gradient)
        },
        &session,
        options,
    );
    let gradient = compiled.execute((), two)?.copy_to_host()?;
    let gradient = gradient.elements::<f32>()?[0];
    println!("bounded gradient = {gradient:.5}");
    assert!((gradient - 0.35355).abs() < 1e-4);

    // Compound a balance of 100 with three rates in a scan.
    let balance = place(Array::scalar(100.0f32)?)?;
    let rates = place(Array::vector(vec![0.1f32, 0.2, -0.1])?)?;
    let (total, balances) = compound(balance.clone(), rates.clone())?;
    let total = total.copy_to_host()?;
    let balances = balances.copy_to_host()?;
    println!("balances = {balances}, final balance = {total}");

    // Differentiate with respect to the rates, holding the balance fixed.
    let gradient = differentiate_at(rates.clone())
        .with_captures(balance.clone())
        .gradient(|rates, balance| Ok(compound(balance, rates)?.0))?;
    println!(
        "gradient with respect to the rates = {}",
        gradient.copy_to_host()?
    );

    Ok(())
}
// ANCHOR_END: main
