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
    // Trace the tiled kernel. Forward mode keeps the value and tangent
    // together in a single kernel call.
    let signal = ArrayType::new_static(DataType::F32, [5]);
    let plain = trace_with_context(
        |_, samples: ArrayTracer| square_samples(&samples),
        signal.clone(),
    )?;
    let program = plain.into_flat_program().jvp()?;
    assert_eq!(program.entry_region_ref().instructions().len(), 1);

    // Build the same derivative directly. Select input 0 and run all
    // three tiles on the host with a tangent of one at every sample.
    let samples = Array::vector(vec![-2.0f32, 1.0, 3.0, -4.0, 5.0])?;
    let direction = Array::vector(vec![1.0f32; 5])?;
    let definition = square_samples::definition(&signal)?;
    let fused = definition.verify()?.jvp(&[0])?;
    let inputs = vec![samples.clone(), direction.clone()];
    let expected = fused.interpret(inputs, 3)?;
    println!("value = {}", expected[0]);
    println!("tangent = {}", expected[1]);

    // Stage the tiled kernel with a pure fallback, an ordinary program
    // that computes the same squares. Forward mode uses the fallback.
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

    // Run the fallback derivative with XLA on the same inputs.
    let session = Session::new()?;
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

    // Compare both results with the fused derivative. Check the tiled
    // kernel separately because the fallback never called it.
    assert_eq!(value.copy_to_host()?, expected[0]);
    assert_eq!(tangent.copy_to_host()?, expected[1]);
    assert_eq!(square_samples(&samples)?, expected[0]);
    let slope = Array::vector(vec![-4.0f32, 2.0, 6.0, -8.0, 10.0])?;
    assert_eq!(expected[1], slope);

    // Try the explicit rule on the same inputs. It calls the kernel for
    // the value, so XLA needs a kernel compiler binding.
    match rule_jvp.interpret_in_context(&session, inputs) {
        Ok(_) => return Err("expected a missing compiler binding".into()),
        Err(error) => println!("{error}"),
    }

    Ok(())
}
// ANCHOR_END: main
