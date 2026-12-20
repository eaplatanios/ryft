// ANCHOR: imports
use ryft::xla::{PlacementOptions, Session};
use ryft::{
    Array, ArrayType, Compare, DomainTracer, Exp, FillLike, Ln1p, Logistic,
    Mul, ProgramError, ProjectedContext, Select, composite, differentiate_at,
};
// ANCHOR_END: imports

// ANCHOR: main
/// Value that a composite and its rules receive for XLA arrays.
type ArrayTracer = DomainTracer<ProjectedContext<Session, ArrayType>>;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Create a session, which connects this program to the devices that
    // XLA can run on, and copy a large input and a unit tangent to a device.
    let session = Session::new()?;
    let (large, one) = session.place(
        (Array::scalar(100.0f32)?, Array::scalar(1.0f32)?),
        PlacementOptions::default(),
    )?;

    // Differentiate softplus as written at the large input. The value is
    // right, but the derivative of the branch that `select` discards is
    // 0 · e¹⁰⁰ = 0 · ∞, which makes the gradient NaN.
    let (value, gradient) =
        differentiate_at(large.clone()).value_and_gradient(softplus)?;
    let value = value.copy_to_host()?.elements::<f32>()?[0];
    let gradient = gradient.copy_to_host()?.elements::<f32>()?[0];
    println!("automatic: value = {value:.4}, gradient = {gradient:.4}");
    assert!(gradient.is_nan());

    // Create a composite, which computes softplus as before but which
    // differentiation replaces with the JVP rule `softplus_jvp`.
    let stable = composite(|x: ArrayTracer| softplus(x)).with_jvp(softplus_jvp);
    let gradient =
        differentiate_at(large.clone()).gradient(|x| stable.call(x))?;
    let gradient = gradient.copy_to_host()?.elements::<f32>()?[0];
    let (_, tangent) =
        differentiate_at(large.clone()).jvp(one.clone(), |x| stable.call(x))?;
    let tangent = tangent.copy_to_host()?.elements::<f32>()?[0];
    println!("with_jvp: gradient = {gradient:.4}, tangent = {tangent:.4}");
    assert_eq!((gradient, tangent), (1.0, 1.0));

    // Compare the rule with a central finite difference at an input where
    // softplus as written is accurate.
    let x = 0.5f32;
    let step = 1e-2f32;
    let (above, below, point) = session.place(
        (Array::scalar(x + step)?, Array::scalar(x - step)?, Array::scalar(x)?),
        PlacementOptions::default(),
    )?;
    let above = softplus(above)?.copy_to_host()?.elements::<f32>()?[0];
    let below = softplus(below)?.copy_to_host()?.elements::<f32>()?[0];
    let estimate = (above - below) / (2.0 * step);
    let gradient = differentiate_at(point).gradient(|x| stable.call(x))?;
    let gradient = gradient.copy_to_host()?.elements::<f32>()?[0];
    println!("at {x}: gradient = {gradient:.4}, estimate = {estimate:.4}");
    assert!((gradient - estimate).abs() < 1e-3);

    // Create a composite with reverse mode rules instead. The forward rule
    // returns the output and the residual σ(x), which the backward rule
    // multiplies with the output cotangent.
    let reverse = composite(|x: ArrayTracer| softplus(x)).with_vjp(
        |x| {
            let slope = x.logistic()?;
            Ok((softplus(x)?, slope))
        },
        |slope, cotangent| slope.mul(&cotangent),
    );
    let gradient =
        differentiate_at(large.clone()).gradient(|x| reverse.call(x))?;
    let gradient = gradient.copy_to_host()?.elements::<f32>()?[0];
    println!("with_vjp: gradient = {gradient:.4}");
    assert_eq!(gradient, 1.0);

    // Differentiate the reverse mode composite in forward mode,
    // for which it has no rule.
    let error = differentiate_at(large.clone())
        .jvp(one.clone(), |x| reverse.call(x))
        .expect_err("a VJP rule alone does not support forward mode");
    println!("forward mode error: {error}");

    // Allow Ryft to derive the forward rule from the primal while keeping
    // the custom backward rule. Here `select` discards the NaN tangent.
    let both = reverse.with_jvp_from_primal();
    let (_, tangent) = differentiate_at(large).jvp(one, |x| both.call(x))?;
    let tangent = tangent.copy_to_host()?.elements::<f32>()?[0];
    println!("with_jvp_from_primal: tangent = {tangent:.4}");
    assert_eq!(tangent, 1.0);

    Ok(())
}
// ANCHOR_END: main
