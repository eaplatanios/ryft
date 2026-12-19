// ANCHOR: layer
/// Computes `Σⱼ sin(hⱼ)²` for the hidden values `h = x · w` of one layer,
/// tagging `h` with the name `hidden`.
fn layer<A: Dot + Mul + Reduce + Sin + Tag>(
    x: A,
    w: A,
) -> Result<A, ProgramError> {
    let dimensions = DotDimensionNumbers::new(vec![0], vec![0], vec![], vec![]);
    let hidden = x.dot(&w, &dimensions)?.tag("hidden")?;
    let activation = hidden.sin()?;
    activation.mul(&activation)?.sum(&[0])
}
// ANCHOR_END: layer
