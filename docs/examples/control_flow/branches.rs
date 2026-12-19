// ANCHOR: functions
/// Computes `(x + 1) / 2`, the tangent line of the square root at 1.
fn tangent_line<A: ArrayOperations>(x: &A) -> Result<A, ProgramError> {
    let half = &x.fill_like(0.5f32)?;
    half.add(&x.mul(half)?)
}

/// Computes the square root of a scalar above 1 and continues it below 1
/// with its tangent line. Only the branch that the predicate selects runs.
fn extended_sqrt<V>(x: V) -> Result<V, ProgramError>
where
    V: ArrayOperations + Condition,
    Tracer<NestedTracingContext<V::Domain>>: ArrayOperations,
{
    let above = x.greater_than(&x.one_like()?)?;
    above.condition(|x| x.sqrt(), |x| tangent_line(&x), x)
}

/// Computes the same function for every element with `select`, which
/// receives both the square roots and the tangent line of every element.
fn extended_sqrt_select<A: ArrayOperations>(x: &A) -> Result<A, ProgramError> {
    let above = x.greater_than(&x.one_like()?)?;
    above.select(&x.sqrt()?, &tangent_line(x)?)
}

/// Computes the same function, but replaces the elements at or below 1 with
/// 1 before taking their square roots.
fn extended_sqrt_guarded<A: ArrayOperations>(x: &A) -> Result<A, ProgramError> {
    let above = x.greater_than(&x.one_like()?)?;
    let safe = above.select(x, &x.one_like()?)?;
    above.select(&safe.sqrt()?, &tangent_line(x)?)
}
// ANCHOR_END: functions
