// ANCHOR: newton
/// Computes the square root of `a` with Newton's method. Each iteration
/// replaces the estimate `y` with `(y + a / y) / 2`, and the loop stops once
/// `y * y` is within `1e-5` of `a`.
fn newton_sqrt<V>(a: V, options: WhileOptions) -> Result<V, ProgramError>
where
    V: Value<Domain: While>,
    Tracer<NestedTracingContext<V::Domain>>: ArrayOperations,
{
    // The loop state holds the input and the estimate, which starts at the
    // input. The condition returns one Boolean, and the body returns the
    // next state.
    let (_, root) = r#while(
        |(a, y)| {
            let error = y.mul(&y)?.sub(&a)?.abs()?;
            error.greater_than(&error.fill_like(1e-5f32)?)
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
    // The body receives the iteration index, the balance it carries and the
    // rate of this step. It returns the next balance twice, once to carry
    // and once to stack into the output.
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
