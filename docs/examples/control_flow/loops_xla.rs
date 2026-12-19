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

    // Run the loop eagerly. The square root of 2 is about 1.41421.
    let two = place(Array::scalar(2.0f32)?)?;
    let root = newton_sqrt(two.clone(), WhileOptions::new())?;
    println!("newton_sqrt(2) = {}", root.copy_to_host()?);

    // Differentiate through the loop. The derivative of the square root
    // at 2 is 1 / (2 sqrt(2)), which is about 0.35355.
    let gradient = differentiate_at(two.clone())
        .gradient(|a| newton_sqrt(a, WhileOptions::new()))?;
    let gradient = gradient.copy_to_host()?;
    println!("gradient = {gradient}");
    assert!((gradient.elements::<f32>()?[0] - 0.35355).abs() < 1e-4);

    // Batch the loop over three inputs. The loop runs until every input has
    // converged, and an input that has converged keeps its estimate.
    let inputs = place(Array::vector(vec![1.0f32, 2.0, 9.0])?)?;
    let roots = batch(
        |a| newton_sqrt(a, WhileOptions::new()),
        inputs,
        BatchAxis::new(0),
        BatchAxis::new(0),
        None,
    )?;
    println!("batched roots = {}", roots.copy_to_host()?);

    // Compile the gradient with `jit` for one device. The dispatcher traces
    // the function into a program, which cannot run the loop backward, so
    // the first call fails. The program prints the first clause of the
    // error message.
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

    // Bound the loop to at most 20 iterations, which lets the traced
    // program store what it needs to run the loop backward.
    let bounded = WhileOptions::new().with_iteration_bound(20)?;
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

    // Compound a balance of 100 with three rates in a scan.
    let balance = place(Array::scalar(100.0f32)?)?;
    let rates = place(Array::vector(vec![0.1f32, 0.2, -0.1])?)?;
    let (total, balances) = compound(balance.clone(), rates.clone())?;
    let total = total.copy_to_host()?;
    let balances = balances.copy_to_host()?;
    println!("balances = {balances}, final balance = {total}");

    // Differentiate the final balance with respect to the rates.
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
