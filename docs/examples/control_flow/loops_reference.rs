// ANCHOR: imports
use ryft::{
    Abs, Add, Array, ArrayOperations, BatchAxis, Compare, Div, FillLike, Mul,
    NestedTracingContext, OneLike, ProgramError, Scan, ScanOptions, Sub,
    Tracer, Value, While, WhileOptions, batch, differentiate_at, scan, trace,
    r#while,
};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), ProgramError> {
    // Run the loop eagerly. The square root of 2 is about 1.41421.
    let two = Array::scalar(2.0f32)?;
    let root = newton_sqrt(two.clone(), WhileOptions::new())?;
    println!("newton_sqrt(2) = {root}");

    // Differentiate through the loop. The derivative of the square root
    // at 2 is 1 / (2 sqrt(2)), which is about 0.35355.
    let gradient = differentiate_at(two.clone())
        .gradient(|a| newton_sqrt(a, WhileOptions::new()))?;
    println!("gradient = {gradient}");
    assert!((gradient.elements::<f32>()?[0] - 0.35355).abs() < 1e-4);

    // Batch the loop over three inputs. The loop runs until every input has
    // converged, and an input that has converged keeps its estimate.
    let inputs = Array::vector(vec![1.0f32, 2.0, 9.0])?;
    let roots = batch(
        |a| newton_sqrt(a, WhileOptions::new()),
        inputs,
        BatchAxis::new(0),
        BatchAxis::new(0),
        None,
    )?;
    println!("batched roots = {roots}");

    // Trace the gradient into a program instead of computing it eagerly.
    // The traced program cannot run the loop backward, so tracing fails.
    // The program prints the first clause of the error message.
    let traced = trace(
        |a| {
            let gradient = differentiate_at(a)
                .gradient(|a| newton_sqrt(a, WhileOptions::new()))?;
            Ok(gradient)
        },
        two.clone(),
    );
    match traced {
        Err(error) => {
            let message = error.to_string();
            println!("{}", message.split(" (").next().unwrap_or_default());
        }
        Ok(_) => panic!("a staged unbounded loop should not transpose"),
    }

    // Bound the loop to at most 20 iterations, which lets the traced
    // program store what it needs to run the loop backward.
    let bounded = WhileOptions::new().with_iteration_bound(20)?;
    let (_, program) = trace(
        |a| {
            let gradient = differentiate_at(a)
                .gradient(|a| newton_sqrt(a, bounded.clone()))?;
            Ok(gradient)
        },
        two.clone(),
    )?;
    let gradient = program.interpret(two)?.elements::<f32>()?[0];
    println!("bounded gradient = {gradient:.5}");

    // Compound a balance of 100 with three rates in a scan.
    let balance = Array::scalar(100.0f32)?;
    let rates = Array::vector(vec![0.1f32, 0.2, -0.1])?;
    let (total, balances) = compound(balance.clone(), rates.clone())?;
    println!("balances = {balances}, final balance = {total}");

    // Differentiate the final balance with respect to the rates, eagerly
    // and in a traced program.
    let gradient = differentiate_at(rates.clone())
        .with_captures(balance.clone())
        .gradient(|rates, balance| Ok(compound(balance, rates)?.0))?;
    println!("gradient with respect to the rates = {gradient}");
    let (_, program) = trace(
        |(rates, balance)| {
            let gradient = differentiate_at(rates)
                .with_captures(balance)
                .gradient(|rates, balance| Ok(compound(balance, rates)?.0))?;
            Ok(gradient)
        },
        (rates.clone(), balance.clone()),
    )?;
    assert_eq!(program.interpret((rates, balance))?, gradient);

    Ok(())
}
// ANCHOR_END: main
