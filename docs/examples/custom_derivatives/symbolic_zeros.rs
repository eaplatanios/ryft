// ANCHOR: imports
use ryft::{
    Add, Array, ArrayOperation, Compare, DomainTracer, EagerContext, Exp,
    FillLike, Ln1p, Logistic, MaybeZero, Mul, ProgramError, Select, Typed,
    composite, differentiate_at,
};
// ANCHOR_END: imports

// ANCHOR: main
/// Value that a composite and its rules receive for reference arrays.
type ArrayTracer = DomainTracer<EagerContext<Array, ArrayOperation<Array>>>;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Create `scale · softplus(x)` with a JVP rule that receives each input
    // tangent as a value or as a structural zero, and skips the term of a
    // zero tangent.
    let scaled = composite(|(scale, x): (ArrayTracer, ArrayTracer)| {
        scale.mul(&softplus(x)?)
    })
    .with_symbolic_zero_jvp(|(scale, x), (scale_tangent, x_tangent)| {
        println!(
            "rule traced: scale tangent is zero = {}, x tangent is zero = {}",
            matches!(scale_tangent, MaybeZero::Zero(_)),
            matches!(x_tangent, MaybeZero::Zero(_)),
        );

        // Compute the primal even if both tangents are structural zeros.
        let value = softplus(x.clone())?;
        let output = scale.mul(&value)?;

        // Form only the terms of the product rule that can contribute.
        let scale_term = match scale_tangent {
            MaybeZero::Value(tangent) => Some(tangent.mul(&value)?),
            MaybeZero::Zero(_) => None,
        };
        let x_term = match x_tangent {
            MaybeZero::Value(tangent) => {
                Some(scale.mul(&x.logistic()?)?.mul(&tangent)?)
            }
            MaybeZero::Zero(_) => None,
        };

        // Keep a structural zero when neither term contributes.
        let tangent = match (scale_term, x_term) {
            (Some(left), Some(right)) => MaybeZero::Value(left.add(&right)?),
            (Some(term), None) | (None, Some(term)) => MaybeZero::Value(term),
            (None, None) => MaybeZero::Zero(output.r#type().into_owned()),
        };
        Ok((output, tangent))
    });

    // Differentiate with respect to `x` alone. The scale is a capture,
    // so its tangent is a structural zero.
    let scale = Array::scalar(3.0f32)?;
    let x = Array::scalar(0.5f32)?;
    let gradient = differentiate_at(x.clone())
        .with_captures(scale.clone())
        .gradient(|x, scale| scaled.call((scale, x)))?;
    let gradient = gradient.elements::<f32>()?[0];
    println!("x gradient = {gradient:.4}");

    // Differentiate with respect to both inputs, which traces the rule again
    // for the new pattern of zero tangents.
    let (scale_gradient, x_gradient) =
        differentiate_at((scale, x)).gradient(|inputs| scaled.call(inputs))?;
    let scale_gradient = scale_gradient.elements::<f32>()?[0];
    let x_gradient = x_gradient.elements::<f32>()?[0];
    println!(
        "scale gradient = {scale_gradient:.4}, x gradient = {x_gradient:.4}"
    );
    assert_eq!(x_gradient, gradient);
    assert!((scale_gradient - 0.5f32.exp().ln_1p()).abs() < 1e-6);

    Ok(())
}
// ANCHOR_END: main
