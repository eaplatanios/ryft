// ANCHOR: imports
use ryft::xla::{
    ArrayTracer, KernelStagingContext, PlacementOptions, Session, Value,
    trace_with_context,
};
use ryft::{
    Add, Array, ArrayType, DataType, DomainTracingContext, Mul,
    ParameterProjection, kernel,
};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Specialize the kernel for five samples. All three traces use this
    // input type so that only the derivative rule changes.
    let signal = ArrayType::new_static(DataType::F32, [5]);
    let definition = square_samples::definition(&signal)?;

    // Differentiate an ordinary call. Ryft never differentiates the body of
    // a kernel, so the transform stops at the call.
    let plain = trace_with_context(
        |_, samples: ArrayTracer| square_samples(&samples),
        signal.clone(),
    )?;
    match plain.into_flat_program().jvp() {
        Ok(_) => return Err("expected a missing derivative rule".into()),
        Err(error) => println!("{error}"),
    }

    // Stage the call with a pure fallback, an ordinary program that
    // computes the same squares. Forward mode differentiates the fallback.
    let with_fallback = trace_with_context(
        |context: &DomainTracingContext<Session>, samples: ArrayTracer| {
            let fallback =
                context.trace_projected(&samples, |_, x| x.mul(&x))?;
            let outputs = context.stage_kernel_with_fallback(
                &definition,
                &fallback,
                &[samples.into_value()],
            )?;
            outputs.project_parameters::<ArrayType>()
        },
        signal.clone(),
    )?;
    let fallback_jvp = with_fallback.into_flat_program().jvp()?;
    println!("{fallback_jvp}");

    // Stage the call with an explicit forward mode rule instead. The rule
    // returns the value and the tangent 2x dx, and calls the kernel for the
    // value.
    let with_rule = trace_with_context(
        |context: &DomainTracingContext<Session>, samples: ArrayTracer| {
            let rule = context.trace_projected_jvp(&samples, |x, dx| {
                Ok((square_samples(&x)?, x.add(&x)?.mul(&dx)?))
            })?;
            let outputs = context.stage_kernel_with_jvp(
                &definition,
                &rule,
                &[samples.into_value()],
            )?;
            outputs.project_parameters::<ArrayType>()
        },
        signal,
    )?;
    let rule_jvp = with_rule.into_flat_program().jvp()?;

    // Run the fallback derivative with XLA at x = samples and dx = 1.
    let session = Session::new()?;
    let samples = Array::vector(vec![-2.0f32, 1.0, 3.0, -4.0, 5.0])?;
    let direction = Array::vector(vec![1.0f32; 5])?;
    let inputs = session
        .place([samples.clone(), direction], PlacementOptions::default())?
        .into_iter()
        .map(Value::Array)
        .collect::<Vec<_>>();
    let outputs =
        fallback_jvp.interpret_in_context(&session, inputs.clone())?;
    let [Value::Array(value), Value::Array(tangent)] = outputs.as_slice()
    else {
        return Err("expected a value and a tangent".into());
    };
    let value = value.copy_to_host()?;
    let tangent = tangent.copy_to_host()?;
    println!("value = {value}");
    println!("tangent = {tangent}");

    // Compare the value with a separate run of the kernel on the host.
    // The derivative itself used only the fallback.
    assert_eq!(value, square_samples(&samples)?);
    let slope = Array::vector(vec![-4.0f32, 2.0, 6.0, -8.0, 10.0])?;
    assert_eq!(tangent, slope);

    // Try the explicit rule on the same inputs. It calls the kernel for
    // the value, so XLA needs a kernel compiler binding.
    match rule_jvp.interpret_in_context(&session, inputs) {
        Ok(_) => return Err("expected a missing compiler binding".into()),
        Err(error) => println!("{error}"),
    }

    Ok(())
}
// ANCHOR_END: main
