// ANCHOR: imports
use ryft::{Batch, BatchAxis, differentiate_at};
// ANCHOR_END: imports

// ANCHOR: close
/// Checks that two arrays of `f32` elements agree up to rounding.
fn assert_close(actual: &Array, expected: &Array) -> Result<(), ProgramError> {
    assert_eq!(actual.r#type().shape(), expected.r#type().shape());
    let actual = actual.elements::<f32>()?;
    let expected = expected.elements::<f32>()?;
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(&expected) {
        let tolerance = 1e-6 * expected.abs().max(1.0);
        assert!((actual - expected).abs() <= tolerance);
    }

    Ok(())
}
// ANCHOR_END: close

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Pair the sides of two triangles and use ones as the direction
    // along which to measure the change in each length.
    let left = Array::vector(vec![3.0f32, 5.0])?;
    let right = Array::vector(vec![4.0f32, 12.0])?;
    let ones = Array::vector(vec![1.0f32, 1.0])?;

    // Select the family that includes `hypotenuse` for the new operation.
    // The composition uses the built-in family throughout.
    let context = ExtendedContext::new();

    // Differentiate in forward mode along both inputs, and compare with the
    // composition.
    let (_, tangent) = differentiate_at((left.clone(), right.clone()))
        .in_context(&context)
        .jvp((ones.clone(), ones.clone()), |(left, right)| {
            bind_hypotenuse(&left, &right)
        })?;
    let (_, expected) = differentiate_at((left.clone(), right.clone()))
        .jvp((ones.clone(), ones.clone()), |(left, right)| {
            composed_hypotenuse(&left, &right)
        })?;
    println!("forward mode = {:?}", tangent.elements::<f32>()?);
    assert_close(&tangent, &expected)?;

    // Differentiate with respect to `left` only. `right` is a capture, so the
    // rule receives a structural zero as its tangent.
    let (_, tangent) = differentiate_at(left.clone())
        .with_captures(right.clone())
        .in_context(&context)
        .jvp(ones.clone(), |left, right| bind_hypotenuse(&left, &right))?;
    let (_, expected) = differentiate_at(left.clone())
        .with_captures(right.clone())
        .jvp(ones.clone(), |left, right| composed_hypotenuse(&left, &right))?;
    println!("forward mode, left only = {:?}", tangent.elements::<f32>()?);
    assert_close(&tangent, &expected)?;

    // Differentiate in reverse mode, which transposes the linear part of the
    // forward mode rule.
    let (_, pullback) = differentiate_at((left.clone(), right.clone()))
        .in_context(&context)
        .vjp(|(left, right)| bind_hypotenuse(&left, &right))?;
    let (left_cotangent, right_cotangent) =
        pullback.apply_materialized(ones.clone())?;
    let (_, pullback) = differentiate_at((left.clone(), right.clone()))
        .vjp(|(left, right)| composed_hypotenuse(&left, &right))?;
    let (left_expected, right_expected) =
        pullback.apply_materialized(ones.clone())?;
    println!(
        "reverse mode = {:?} {:?}",
        left_cotangent.elements::<f32>()?,
        right_cotangent.elements::<f32>()?,
    );
    assert_close(&left_cotangent, &left_expected)?;
    assert_close(&right_cotangent, &right_expected)?;

    // Transpose a program that applies `hypotenuse` itself, which is not
    // linear.
    let input_type = left.r#type().into_owned();
    let (_, program) =
        TracingContext::<Array, ExtendedOperation<Array>>::trace(
            |(left, right)| bind_hypotenuse(&left, &right),
            (input_type.clone(), input_type.clone()),
        )?;
    let error = program.transpose().unwrap_err();
    println!("error: {error}");

    // Partially evaluate the length of a vector with three components when
    // only the first two components are known.
    let depth = Array::vector(vec![84.0f32, 0.0])?;
    let (_, program) =
        TracingContext::<Array, ExtendedOperation<Array>>::trace(
            |inputs: Vec<_>| {
                let length = bind_hypotenuse(&inputs[0], &inputs[1])?;
                Ok(vec![bind_hypotenuse(&length, &inputs[2])?])
            },
            vec![input_type.clone(); 3],
        )?;
    let evaluation = program.partially_evaluate(&[
        PartialValue::Known(left.clone()),
        PartialValue::Known(right.clone()),
        PartialValue::Unknown(input_type),
    ])?;
    println!("{}", evaluation.program());
    let output = evaluation.interpret(&context, &[depth.clone()])?;
    let expected =
        composed_hypotenuse(&composed_hypotenuse(&left, &right)?, &depth)?;
    println!("partially evaluated = {:?}", output[0].elements::<f32>()?);
    assert_close(&output[0], &expected)?;

    // Batch over the rows of a matrix, with `right` shared by every row.
    let rows = Array::matrix(2, 2, vec![3.0f32, 5.0, 6.0, 10.0])?;
    let output = context.batch(
        |(rows, right)| bind_hypotenuse(&rows, &right),
        (rows.clone(), right.clone()),
        (BatchAxis::new(0), BatchAxis::replicated()),
        BatchAxis::new(0),
        None,
    )?;
    let expected = rows.domain().batch(
        |(rows, right)| composed_hypotenuse(&rows, &right),
        (rows.clone(), right),
        (BatchAxis::new(0), BatchAxis::replicated()),
        BatchAxis::new(0),
        None,
    )?;
    println!("batched = {:?}", output.elements::<f32>()?);
    assert_close(&output, &expected)?;

    Ok(())
}
// ANCHOR_END: main
