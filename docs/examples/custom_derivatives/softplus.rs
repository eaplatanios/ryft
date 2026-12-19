// ANCHOR: softplus
/// Computes `ln(1 + eˣ)`, or `x` itself where `x > 30`, because `eˣ`
/// overflows `f32` above about 88.7.
fn softplus<A: Compare + Exp + FillLike + Ln1p + Select>(
    x: A,
) -> Result<A, ProgramError> {
    let large = x.greater_than(&x.fill_like(30.0f32)?)?;
    large.select(&x, &x.exp()?.ln_1p()?)
}
// ANCHOR_END: softplus

// ANCHOR: softplus_jvp
/// Returns `softplus(x)` and its tangent `σ(x) ẋ`, where the logistic
/// function `σ(x) = 1 / (1 + e⁻ˣ)` is finite for every `x`.
fn softplus_jvp<A>(x: A, tangent: A) -> Result<(A, A), ProgramError>
where
    A: Compare + Exp + FillLike + Ln1p + Logistic + Mul + Select,
{
    let slope = x.logistic()?;
    Ok((softplus(x)?, slope.mul(&tangent)?))
}
// ANCHOR_END: softplus_jvp
