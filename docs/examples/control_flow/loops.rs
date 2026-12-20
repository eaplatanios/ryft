// ANCHOR: newton
/// Relative tolerance for the squared estimate.
const TOLERANCE: f32 = 1e-5;

/// Estimates the square root of an `F32` scalar between 1 and 100. Check
/// the residual after the loop because the iteration bound can stop it
/// before the estimate converges.
fn newton_sqrt<V>(a: V, options: WhileOptions) -> Result<V, ProgramError>
where
    V: Value<Domain: While>,
    Tracer<NestedTracingContext<V::Domain>>: ArrayOperations,
{
    // Carry the input and the estimate, starting with the input itself.
    // Scale the allowed error by the input so larger squares can still
    // pass the test after rounding.
    let (_, root) = r#while(
        |(a, y)| {
            let error = y.mul(&y)?.sub(&a)?.abs()?;
            let tolerance = a.mul(&a.fill_like(TOLERANCE)?)?;
            error.greater_than(&tolerance)
        },
        |(a, y)| {
            let next = y.add(&a.div(&y)?)?.mul(&y.fill_like(0.5f32)?)?;
            Ok((a, next))
        },
        (a.clone(), a),
        options,
    )?;

    Ok(root)
}
// ANCHOR_END: newton

// ANCHOR: compound
/// Grows `balance` by each of the `rates` in turn and returns the final
/// balance together with the balance after every step.
fn compound<V>(balance: V, rates: V) -> Result<(V, V), ProgramError>
where
    V: Value<Domain: Scan>,
    Tracer<NestedTracingContext<V::Domain>>: ArrayOperations,
{
    // Visit the rates in order. Return the updated balance twice so the
    // scan carries it into the next step and stacks it into the output.
    scan(
        |_, balance, rate| {
            let next = balance.mul(&rate.add(&rate.one_like()?)?)?;
            Ok((next.clone(), next))
        },
        balance,
        rates,
        ScanOptions::new(),
    )
}
// ANCHOR_END: compound
